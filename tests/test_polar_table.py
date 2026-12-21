# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Tests for section polar tables over Reynolds number and flap deflection.

Unit tests use a fake analytic source with data linear in log10(Re) and in
flap deflection, plus planted NaN points. The integration test uses the real
XFOIL binary and skips when no executable is found.
"""

from __future__ import annotations

import os
import shutil
import warnings

import numpy as np
import pytest

from ventorum.aero.polar_table import PolarTable, build_polar_table
from ventorum.core.datatypes import TabulatedAirfoil


_XFOIL_EXE = shutil.which(os.environ.get("VENTORUM_XFOIL", "xfoil"))
needs_xfoil = pytest.mark.skipif(
    _XFOIL_EXE is None, reason="XFOIL executable not found"
)


class _AnalyticSource:
    """Fake polar source with data linear in log10(Re) and flap deflection.

    At fixed angle of attack every coefficient is an affine function of
    log10(Re) and of the flap deflection, so bilinear table interpolation
    reproduces it exactly. ``drop`` maps (Re, flap_deg) to a list of alpha
    values [deg] returned as NaN. ``raise_for`` maps (Re, flap_deg) to an
    exception raised by :meth:`polar`.
    """

    def __init__(self, drop=None, raise_for=None, no_cm=False):
        self.drop = dict(drop or {})
        self.raise_for = dict(raise_for or {})
        self.no_cm = no_cm
        self.calls: list[dict] = []

    @staticmethod
    def _coeffs(Re, flap_deg, alpha_deg):
        logre = float(np.log10(float(Re)))
        alpha = np.radians(np.asarray(alpha_deg, dtype=float))
        a0 = float(np.radians(-2.0))
        cl = (
            2.0 * np.pi * (alpha - a0)
            + 0.12 * (logre - 6.0)
            + 0.012 * float(flap_deg)
        )
        cd = (
            0.0085
            + 0.6 * alpha**2
            - 0.0012 * (logre - 6.0)
            + 0.00025 * float(flap_deg)
        )
        cm = (
            np.zeros_like(alpha)
            - 0.045
            + 0.0008 * (logre - 6.0)
            - 0.0035 * float(flap_deg)
        )
        return cl, cd, cm

    def _make_polar(self, Re, flap_deg, alphas_deg):
        key = (float(Re), float(flap_deg))
        if key in self.raise_for:
            raise self.raise_for[key]
        alphas = np.asarray(list(alphas_deg), dtype=float)
        cl, cd, cm = self._make_coeffs(Re, flap_deg, alphas)
        for bad in self.drop.get(key, []):
            hit = np.flatnonzero(np.isclose(alphas, float(bad)))
            cl[hit] = np.nan
            cd[hit] = np.nan
            cm[hit] = np.nan
        return TabulatedAirfoil(
            name=f"fake Re={Re:g} flap={flap_deg:g}",
            alpha=np.radians(alphas),
            Cl_data=np.asarray(cl, dtype=float),
            Cd_data=np.asarray(cd, dtype=float),
            Cm_data=None if self.no_cm else np.asarray(cm, dtype=float),
            Re=float(Re),
        )

    _make_coeffs = _coeffs

    def polar(self, section, Re, alphas_deg, *, mach=0.0, flap=None, **options):
        flap_deg = 0.0 if flap is None else float(flap[2])
        self.calls.append(
            {"Re": float(Re), "flap_deg": flap_deg, "flap": flap}
        )
        return self._make_polar(float(Re), flap_deg, alphas_deg)


def _std_table(source=None, **kwargs):
    params = {
        "source": _AnalyticSource() if source is None else source,
        "section": "naca 2412",
        "Re_values": [5e5, 1e6],
        "alpha_deg": list(range(-2, 9)),
        "flap_deg": [0.0, 10.0],
        "x_hinge": 0.75,
    }
    params.update(kwargs)
    return build_polar_table(**params)


def test_build_sorts_axes_and_shapes_match():
    table = _std_table(
        Re_values=[1e6, 5e5], flap_deg=[10.0, 0.0], workers=1
    )
    assert list(table.Re) == [5e5, 1e6]
    assert list(table.flap_deg) == [0.0, 10.0]
    assert list(table.alpha_deg) == list(range(-2, 9))
    assert table.Cl.shape == (2, 2, 11)
    assert table.Cd.shape == (2, 2, 11)
    assert table.Cm.shape == (2, 2, 11)
    assert np.all(np.isfinite(table.Cl))
    # Data stays attached to its (Re, flap) pair after sorting.
    cl_low, _, _ = _AnalyticSource._coeffs(5e5, 0.0, [0.0])
    assert table.Cl[0, 0, 2] == pytest.approx(float(cl_low[0]))


def test_interpolation_matches_log_linear_data():
    table = _std_table(workers=1)
    re_mid = float(np.sqrt(5e5 * 1e6))
    polar = table.at(re_mid, 5.0)
    assert table.last_dropped == 0
    assert len(polar.alpha) == 11
    for deg in (-2.0, 0.0, 3.0, 8.0):
        cl_e, cd_e, cm_e = _AnalyticSource._coeffs(re_mid, 5.0, [deg])
        assert polar.Cl(np.radians(deg)) == pytest.approx(float(cl_e[0]), rel=1e-12)
        assert polar.Cd(np.radians(deg)) == pytest.approx(float(cd_e[0]), rel=1e-12)
        assert polar.Cm(np.radians(deg)) == pytest.approx(float(cm_e[0]), rel=1e-12)
    # Queries on grid nodes return the node values.
    node = table.at(1e6, 10.0)
    cl_e, _, _ = _AnalyticSource._coeffs(1e6, 10.0, [3.0])
    assert node.Cl(np.radians(3.0)) == pytest.approx(float(cl_e[0]), rel=1e-12)
    assert node.Re == pytest.approx(1e6)


def test_nan_neighbours_drop_alpha_and_count_is_recorded():
    source = _AnalyticSource(drop={(5e5, 0.0): [8.0]})
    table = _std_table(source=source, workers=1)
    assert float(np.sum(np.isnan(table.Cl))) == 1.0
    # The stencil of this query holds the NaN corner, so alpha 8 is dropped.
    polar = table.at(float(np.sqrt(5e5 * 1e6)), 5.0)
    assert table.last_dropped == 1
    assert len(polar.alpha) == 10
    assert 8.0 not in np.degrees(np.asarray(polar.alpha))
    assert "1 of 11" in polar.name
    # The clean corner keeps the full grid when queried on its node.
    clean = table.at(1e6, 10.0)
    assert table.last_dropped == 0
    assert len(clean.alpha) == 11
    assert "0 of 11" in clean.name
    # The NaN node itself loses that alpha point.
    dirty = table.at(5e5, 0.0)
    assert table.last_dropped == 1
    assert len(dirty.alpha) == 10


def test_last_dropped_is_isolated_per_thread():
    """Concurrent calls to PolarTable.at on a shared table keep last_dropped per thread."""
    import threading

    source = _AnalyticSource(drop={(5e5, 0.0): [-2.0, 8.0]})
    table = _std_table(source=source, workers=1)
    t1_called = threading.Event()
    t2_called = threading.Event()
    seen: dict[str, int] = {}

    def worker_dirty():
        table.at(5e5, 0.0)
        t1_called.set()
        assert t2_called.wait(timeout=5.0)
        seen["dirty"] = table.last_dropped

    def worker_clean():
        assert t1_called.wait(timeout=5.0)
        table.at(1e6, 10.0)
        seen["clean"] = table.last_dropped
        t2_called.set()

    th1 = threading.Thread(target=worker_dirty)
    th2 = threading.Thread(target=worker_clean)
    th1.start()
    th2.start()
    th1.join(timeout=5.0)
    th2.join(timeout=5.0)
    assert seen == {"dirty": 2, "clean": 0}


def test_out_of_range_queries_raise():
    table = _std_table(workers=1)
    with pytest.raises(ValueError):
        table.at(4e5, 0.0)
    with pytest.raises(ValueError):
        table.at(2e6, 0.0)
    with pytest.raises(ValueError):
        table.at(5e5, -1.0)
    with pytest.raises(ValueError):
        table.at(5e5, 11.0)
    with pytest.raises(ValueError):
        table.at(float("nan"), 0.0)
    # Boundary queries are inside the range.
    assert len(table.at(5e5, 0.0).alpha) == 11
    assert len(table.at(1e6, 10.0).alpha) == 11


def test_npz_round_trip_is_exact(tmp_path):
    source = _AnalyticSource(drop={(1e6, 10.0): [0.0]})
    table = _std_table(source=source, workers=1)
    path = tmp_path / "polars.npz"
    assert table.to_npz(path) == path
    back = PolarTable.from_npz(path)
    np.testing.assert_array_equal(back.Re, table.Re)
    np.testing.assert_array_equal(back.flap_deg, table.flap_deg)
    np.testing.assert_array_equal(back.alpha_deg, table.alpha_deg)
    np.testing.assert_array_equal(back.Cl, table.Cl)
    np.testing.assert_array_equal(back.Cd, table.Cd)
    np.testing.assert_array_equal(back.Cm, table.Cm)
    assert back.source_info == table.source_info
    first = table.at(7.5e5, 3.0)
    second = back.at(7.5e5, 3.0)
    np.testing.assert_array_equal(second.alpha, first.alpha)
    np.testing.assert_array_equal(second.Cl_data, first.Cl_data)


def test_calls_run_in_parallel_threads():
    """The builder calls source.polar from several threads at once.

    The batch hook path was dead (no source had the hook and its case
    format did not match). The builder now has one path: a thread pool
    that calls ``source.polar``. Two calls must meet at a barrier, which
    is only possible when they run at the same time.
    """
    import threading

    class _BarrierSource(_AnalyticSource):
        def __init__(self):
            super().__init__()
            self.barrier = threading.Barrier(2, timeout=10.0)
            self.threads: set[int] = set()

        def polar(self, section, Re, alphas_deg, *, mach=0.0, flap=None, **options):
            self.threads.add(threading.get_ident())
            self.barrier.wait()
            return super().polar(section, Re, alphas_deg, mach=mach, flap=flap, **options)

    source = _BarrierSource()
    table = _std_table(source=source, Re_values=[1e6], flap_deg=[0.0, 10.0], workers=2)
    assert len(source.calls) == 2
    assert len(source.threads) == 2
    assert table.Cl.shape == (1, 2, 11)


def test_source_without_hook_still_runs_when_a_batch_attribute_exists():
    """An attribute named like the old hook is ignored: polar() runs."""

    class _OldHookSource(_AnalyticSource):
        def run_xfoil_batch(self, cases, workers=None):
            raise AssertionError("the builder must not call a batch hook")

    table = _std_table(source=_OldHookSource(), workers=2)
    direct = _std_table(source=_AnalyticSource(), workers=1)
    np.testing.assert_array_equal(table.Cl, direct.Cl)


def test_exception_for_one_pair_becomes_nan_in_threads():
    err = RuntimeError("XFOIL did not converge for this case")
    source = _AnalyticSource(raise_for={(1e6, 10.0): err})
    table = _std_table(source=source, workers=3)
    assert np.all(np.isnan(table.Cl[1, 1, :]))
    assert np.all(np.isfinite(table.Cl[0, 0, :]))
    cov = table.coverage()
    assert cov[1, 1] == pytest.approx(0.0)
    gone = table.at(1e6, 10.0)
    assert table.last_dropped == 11
    assert len(gone.alpha) == 0


def test_default_workers_is_the_cpu_count_minus_one(monkeypatch):
    import concurrent.futures

    from ventorum.aero import polar_table as module

    seen: list = []
    real_pool = concurrent.futures.ThreadPoolExecutor

    def recording_pool(max_workers=None, **kwargs):
        seen.append(max_workers)
        return real_pool(max_workers=max_workers, **kwargs)

    monkeypatch.setattr(module.os, "cpu_count", lambda: 5)
    monkeypatch.setattr(module.concurrent.futures, "ThreadPoolExecutor", recording_pool)
    _std_table(source=_AnalyticSource())
    assert seen == [4]
    monkeypatch.setattr(module.os, "cpu_count", lambda: 1)
    calls_before = len(seen)
    _std_table(source=_AnalyticSource())
    # One worker: the calls run one after the other, without a pool.
    assert len(seen) == calls_before


def test_workers_thread_path_matches_sequential():
    threaded = _std_table(source=_AnalyticSource(), workers=2)
    sequential = _std_table(source=_AnalyticSource(), workers=1)
    np.testing.assert_array_equal(threaded.Cl, sequential.Cl)
    np.testing.assert_array_equal(threaded.Cm, sequential.Cm)
    with pytest.raises(ValueError):
        _std_table(source=_AnalyticSource(), workers=0)


@pytest.mark.parametrize("tuned", [True, False])
def test_ventorum2d_table_preserves_grid_order_and_drops(monkeypatch, tuned):
    """Complete the first Reynolds number last. Keep the serial data and count."""
    import threading
    from types import SimpleNamespace

    from ventorum.aero import polar_source_v2d
    from ventorum.hardware import profile
    from ventorum.utils import parallel

    # With a profile, the tuned pair of workers overrides a default of one.
    settings = {"panel2d_batch": {"workers": 2, "threads": 1}} if tuned else {}
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": settings})
    monkeypatch.setattr(parallel, "cpu_cores", lambda: 2)
    monkeypatch.setattr(os, "cpu_count", lambda: 2 if tuned else 3)
    source = polar_source_v2d.Ventorum2DPolarSource(cache=False, n_panels=80)
    threads = set()
    done = threading.Event()

    def solve(shape, angles, re, *, height, **kwargs):
        threads.add(threading.get_ident())
        flapped = shape.reference is not None
        lift = angles + re / 1e6 + height + float(flapped)
        return SimpleNamespace(alpha=angles, Cl=lift, Cd=lift / 10, Cm=-lift, Cl_circulation=2 * lift,
                               converged=[True, re < 1e6 or not flapped or height < 0.8])

    monkeypatch.setattr(polar_source_v2d, "solve_viscous", solve)
    grid = dict(source=source, alpha_deg=[0.0, 1.0], h_over_c=[0.5, 0.8])
    expected = _std_table(**grid, workers=1)
    assert threads == {threading.get_ident()}
    assert source.last_dropped == 1
    threads.clear()
    polar = source.polar

    def out_of_order(section, re, angles, *, flap, height):
        if re == 5e5 and flap is None and height == 0.5:
            assert done.wait(timeout=10)
        result = polar(section, re, angles, flap=flap, height=height)
        if re == 1e6 and flap is not None and height == 0.8:
            done.set()
        return result

    monkeypatch.setattr(source, "polar", out_of_order)
    actual = _std_table(**grid)
    assert len(threads) == 2
    assert source.last_dropped == 1
    for field in ("Cl", "Cd", "Cm", "Cl_circulation"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert actual.source_info == expected.source_info


def test_failed_pair_becomes_nan_slice():
    err = RuntimeError("XFOIL failed to converge for any point")
    source = _AnalyticSource(raise_for={(5e5, 10.0): err})
    table = _std_table(source=source, workers=1)
    assert np.all(np.isnan(table.Cl[0, 1, :]))
    assert np.all(np.isfinite(table.Cl[1, 1, :]))
    gone = table.at(5e5, 10.0)
    assert table.last_dropped == 11
    assert len(gone.alpha) == 0


def test_unexpected_error_propagates():
    source = _AnalyticSource(raise_for={(5e5, 0.0): ValueError("bad input")})
    with pytest.raises(ValueError, match="bad input"):
        _std_table(source=source, workers=1)


def test_flap_needs_hinge():
    source = _AnalyticSource()
    with pytest.raises(ValueError, match="x_hinge"):
        _std_table(source=source, x_hinge=None)
    clean = _std_table(source=_AnalyticSource(), flap_deg=[0.0], x_hinge=None)
    assert clean.flap_deg.shape == (1,)
    # Zero deflection runs the clean airfoil without a flap tuple.
    recorded = _AnalyticSource()
    _std_table(source=recorded, flap_deg=[0.0], x_hinge=None, workers=1)
    assert all(call["flap"] is None for call in recorded.calls)
    # Nonzero deflection forwards the hinge position.
    recorded = _AnalyticSource()
    _std_table(
        source=recorded, flap_deg=[10.0], x_hinge=0.75, y_hinge=0.5, workers=1
    )
    assert recorded.calls[0]["flap"] == (0.75, 0.5, 10.0)


def test_coverage_reports_converged_fraction():
    source = _AnalyticSource(drop={(5e5, 0.0): [-2.0, -1.0], (1e6, 10.0): [8.0]})
    table = _std_table(source=source, workers=1)
    cov = table.coverage()
    assert cov.shape == (2, 2)
    assert cov[0, 0] == pytest.approx(9.0 / 11.0)
    assert cov[1, 1] == pytest.approx(10.0 / 11.0)
    assert cov[0, 1] == pytest.approx(1.0)
    assert cov[1, 0] == pytest.approx(1.0)


def test_single_point_table_without_moment():
    source = _AnalyticSource(no_cm=True)
    table = _std_table(
        source=source,
        Re_values=[1e6],
        alpha_deg=[-2.0, 0.0, 2.0],
        flap_deg=[0.0],
        x_hinge=None,
        workers=1,
    )
    assert table.Cl.shape == (1, 1, 3)
    polar = table.at(1e6, 0.0)
    assert len(polar.alpha) == 3
    assert np.all(np.asarray(polar.Cm_data) == 0.0)
    with pytest.raises(ValueError):
        table.at(2e6, 0.0)
    with pytest.raises(ValueError):
        table.at(1e6, 5.0)


def test_source_info_records_source_options_and_version():
    table = _std_table(workers=1)
    info = table.source_info
    assert info["source"] == "_AnalyticSource"
    assert info["section"] == "naca 2412"
    assert info["options"] == {"x_hinge": 0.75, "y_hinge": 0.5}
    assert "version" in info


def test_source_info_uses_the_public_describe_method():
    """Regression: the options of the source were missing and the version came from a private attribute."""

    class _DescribedSource(_AnalyticSource):
        _version = "private value that must not be read"

        def describe(self):
            return {
                "source": "DescribedSource",
                "options": {"ncrit": 7.0, "xtr_top": 0.4, "xtr_bottom": 1.0,
                            "n_panels": 200, "sweep": "from_zero"},
                "version": "fake 1.0",
            }

    table = _std_table(source=_DescribedSource(), workers=1)
    info = table.source_info
    assert info["source"] == "DescribedSource"
    assert info["version"] == "fake 1.0"
    assert info["options"] == {
        "ncrit": 7.0, "xtr_top": 0.4, "xtr_bottom": 1.0, "n_panels": 200,
        "sweep": "from_zero", "x_hinge": 0.75, "y_hinge": 0.5,
    }
    plain = _std_table(source=_AnalyticSource(), workers=1).source_info
    assert plain["version"] == "unknown"


def test_source_info_of_the_xfoil_source_holds_its_options(monkeypatch):
    from ventorum.aero import polar_source

    monkeypatch.setattr(
        polar_source, "xfoil_version", lambda executable=None: "XFOIL Version 6.99"
    )

    class _FakeXfoil(polar_source.XfoilPolarSource):
        def polar(self, section, Re, alphas_deg, *, mach=0.0, flap=None, **options):
            flap_deg = 0.0 if flap is None else float(flap[2])
            return _AnalyticSource()._make_polar(float(Re), flap_deg, alphas_deg)

    source = _FakeXfoil(cache=False, ncrit=7.0, xtr_top=0.4, n_panels=200)
    info = _std_table(source=source, workers=1).source_info
    assert info["source"] == "_FakeXfoil"  # the class name of the source
    assert info["version"] == "XFOIL Version 6.99"
    opts = info["options"]
    assert opts["ncrit"] == 7.0 and opts["xtr_top"] == 0.4
    assert opts["n_panels"] == 200 and opts["sweep"] == "from_zero"
    assert opts["x_hinge"] == 0.75 and opts["y_hinge"] == 0.5


def test_flap_hinge_height_is_a_thickness_fraction():
    recorded = _AnalyticSource()
    _std_table(source=recorded, flap_deg=[0.0, 10.0], x_hinge=0.7, y_hinge=0.25, workers=1)
    flaps = {c["flap"] for c in recorded.calls}
    assert flaps == {None, (0.7, 0.25, 10.0)}
    with pytest.raises(ValueError, match="thickness"):
        _std_table(source=_AnalyticSource(), x_hinge=0.75, y_hinge=1.5, workers=1)


def test_from_npz_rejects_bad_input(tmp_path):
    table = _std_table(workers=1)
    path = tmp_path / "polars.npz"
    table.to_npz(path)
    bad = tmp_path / "bad.npz"
    data = dict(np.load(path, allow_pickle=False))
    del data["Cm"]
    np.savez(bad, **data)
    with pytest.raises(ValueError, match="Cm"):
        PolarTable.from_npz(bad)
    wrong = tmp_path / "wrong.npz"
    data = dict(np.load(path, allow_pickle=False))
    data["Cl"] = data["Cl"][:, :, :-1]
    np.savez(wrong, **data)
    with pytest.raises(ValueError):
        PolarTable.from_npz(wrong)


@pytest.mark.parametrize("defect", ["empty", "truncated", "npy", "metadata", "axis"])
def test_bad_archive_names_the_file(tmp_path, defect):
    path = _std_table(workers=1).to_npz(tmp_path / "bad_table.npz")
    if defect == "empty":
        path.write_bytes(b"")
    elif defect == "truncated":
        path.write_bytes(path.read_bytes()[:-10])
    elif defect == "npy":
        with path.open("wb") as stream:
            np.save(stream, np.zeros(1))
    else:
        with np.load(path, allow_pickle=False) as stored:
            data = dict(stored)
        if defect == "metadata":
            data["source_info"] = "null"
        else:
            data["Re"] = data["Re"][::-1]
        np.savez(path, **data)
    with pytest.raises(ValueError, match=path.name):
        PolarTable.from_npz(path)


def test_source_info_uses_plain_json_values(tmp_path):
    import json

    class Source(_AnalyticSource):
        def describe(self):
            return {"options": {"count": np.int64(30), "inputs": (np.float32(0.5), np.array([1, 2]))}}

    table = _std_table(source=Source(), x_hinge=np.float32(0.75), workers=1)
    info = table.source_info
    assert info["options"]["inputs"] == [0.5, [1, 2]]
    assert json.loads(json.dumps(info, allow_nan=False)) == info
    assert PolarTable.from_npz(table.to_npz(tmp_path / "polar.npz")).source_info == info


@pytest.mark.parametrize("axis", ["Re_values", "flap_deg", "alpha_deg", "h_over_c"])
def test_build_refuses_matrix_axes_before_the_first_call(axis):
    source = _AnalyticSource()
    source.supports_ground = True
    with pytest.raises(ValueError, match=axis):
        _std_table(source=source, workers=1, **{axis: [[1.0, 2.0]]})
    assert not source.calls


@pytest.mark.parametrize("value", [None, object()])
def test_build_refuses_invalid_source_results(value):
    class Source(_AnalyticSource):
        def polar(self, *args, **kwargs):
            return value

    with pytest.raises(TypeError, match="TabulatedAirfoil"):
        _std_table(source=Source(), workers=1)


def test_table_rejects_bad_axes():
    good = {
        "Re": np.array([5e5, 1e6]),
        "flap_deg": np.array([0.0, 10.0]),
        "alpha_deg": np.array([-2.0, 0.0, 2.0]),
    }
    zeros = np.zeros((2, 2, 3))
    with pytest.raises(ValueError, match="ascending"):
        PolarTable(
            Re=np.array([1e6, 5e5]),
            flap_deg=good["flap_deg"],
            alpha_deg=good["alpha_deg"],
            Cl=zeros,
            Cd=zeros,
            Cm=zeros,
        )
    with pytest.raises(ValueError, match="positive"):
        PolarTable(
            Re=np.array([-5e5, 1e6]),
            flap_deg=good["flap_deg"],
            alpha_deg=good["alpha_deg"],
            Cl=zeros,
            Cd=zeros,
            Cm=zeros,
        )
    with pytest.raises(ValueError):
        PolarTable(
            Re=good["Re"],
            flap_deg=good["flap_deg"],
            alpha_deg=np.array([-2.0, -2.0, 2.0]),
            Cl=zeros,
            Cd=zeros,
            Cm=zeros,
        )
    with pytest.raises(ValueError, match="shape"):
        PolarTable(
            Re=good["Re"],
            flap_deg=good["flap_deg"],
            alpha_deg=good["alpha_deg"],
            Cl=np.zeros((2, 2, 2)),
            Cd=zeros,
            Cm=zeros,
        )


def test_build_rejects_bad_inputs():
    with pytest.raises(ValueError):
        _std_table(source=_AnalyticSource(), Re_values=[], workers=1)
    with pytest.raises(ValueError):
        _std_table(source=_AnalyticSource(), Re_values=[-1e5], workers=1)
    with pytest.raises(ValueError):
        _std_table(source=_AnalyticSource(), alpha_deg=[], workers=1)


@needs_xfoil
def test_xfoil_table_covers_range_and_shows_flap_and_reynolds_effects():
    from ventorum.aero.polar_source import XfoilPolarSource

    source = XfoilPolarSource(cache=False)
    table = build_polar_table(
        source,
        "naca 2412",
        [5e5, 1e6],
        list(range(-2, 9)),
        flap_deg=[0.0, 10.0],
        x_hinge=0.75,
        workers=2,
    )
    cov = table.coverage()
    assert cov.shape == (2, 2)
    assert float(cov.min()) > 0.8
    cl_clean = table.at(1e6, 0.0).Cl(np.radians(0.0))
    cl_flap = table.at(1e6, 10.0).Cl(np.radians(0.0))
    assert float(cl_flap) > float(cl_clean)
    cd_low = table.at(5e5, 0.0).Cd(np.radians(2.0))
    cd_high = table.at(1e6, 0.0).Cd(np.radians(2.0))
    assert float(cd_low) > float(cd_high)
    angles = [-2 / 3, 0.0, 1 / 3, 1.5]
    fractional = build_polar_table(source, "naca 0012", [1e6], angles, workers=1)
    np.testing.assert_array_equal(fractional.alpha_deg, angles)
    assert np.isfinite(fractional.Cl).all()


class _AnalyticGroundSource(_AnalyticSource):
    """Analytic polar source supporting height with linear 1/h effect."""

    @staticmethod
    def _coeffs(Re, flap_deg, alpha_deg, height=None):
        cl, cd, cm = _AnalyticSource._coeffs(Re, flap_deg, alpha_deg)
        if height is not None:
            inv_h = 1.0 / float(height)
            cl = cl + 0.05 * inv_h
            cd = cd + 0.005 * inv_h
            cm = cm - 0.01 * inv_h
        return cl, cd, cm

    def _make_polar(self, Re, flap_deg, alphas_deg, height=None):
        key = (float(Re), float(flap_deg))
        if key in self.raise_for:
            raise self.raise_for[key]
        alphas = np.asarray(list(alphas_deg), dtype=float)
        cl, cd, cm = self._coeffs(Re, flap_deg, alphas, height=height)
        for bad in self.drop.get(key, []):
            hit = np.flatnonzero(np.isclose(alphas, float(bad)))
            cl[hit] = np.nan
            cd[hit] = np.nan
            cm[hit] = np.nan
        h_str = f" h={height:g}" if height is not None else ""
        return TabulatedAirfoil(
            name=f"fake Re={Re:g} flap={flap_deg:g}{h_str}",
            alpha=np.radians(alphas),
            Cl_data=np.asarray(cl, dtype=float),
            Cd_data=np.asarray(cd, dtype=float),
            Cm_data=None if self.no_cm else np.asarray(cm, dtype=float),
            Re=float(Re),
        )

    def polar(
        self,
        section,
        Re,
        alphas_deg,
        *,
        mach=0.0,
        flap=None,
        height=None,
        **options,
    ):
        flap_deg = 0.0 if flap is None else float(flap[2])
        self.calls.append(
            {
                "Re": float(Re),
                "flap_deg": flap_deg,
                "flap": flap,
                "height": height,
            }
        )
        return self._make_polar(
            float(Re), flap_deg, alphas_deg, height=height
        )


def test_ground_table_shapes_coverage_and_interpolation():
    source = _AnalyticGroundSource()
    alphas = list(range(-2, 3))
    table = build_polar_table(
        source,
        "naca 2412",
        [5e5, 1e6],
        alphas,
        flap_deg=[0.0, 10.0],
        x_hinge=0.75,
        h_over_c=[0.2, 0.5, 1e3],
        workers=1,
    )
    assert table.h_over_c is not None
    assert np.allclose(table.h_over_c, [0.2, 0.5, 1e3])
    assert table.Cl.shape == (2, 2, 3, 5)
    assert table.Cd.shape == (2, 2, 3, 5)
    assert table.Cm.shape == (2, 2, 3, 5)

    cov = table.coverage()
    assert cov.shape == (2, 2, 3)
    assert np.all(cov == 1.0)

    for re in (5e5, 1e6):
        for flap in (0.0, 10.0):
            for h in (0.2, 0.5, 1e3):
                polar = table.at(re, flap, h_over_c=h)
                for deg in (-2.0, 0.0, 2.0):
                    cl_e, cd_e, cm_e = _AnalyticGroundSource._coeffs(
                        re, flap, [deg], height=h
                    )
                    assert polar.Cl(np.radians(deg)) == pytest.approx(
                        float(cl_e[0]), rel=1e-12
                    )
                    assert polar.Cd(np.radians(deg)) == pytest.approx(
                        float(cd_e[0]), rel=1e-12
                    )
                    assert polar.Cm(np.radians(deg)) == pytest.approx(
                        float(cm_e[0]), rel=1e-12
                    )

    h_mid = 0.3
    polar_interp = table.at(5e5, 0.0, h_over_c=h_mid)
    cl_mid, cd_mid, cm_mid = _AnalyticGroundSource._coeffs(
        5e5, 0.0, [0.0], height=h_mid
    )
    assert polar_interp.Cl(0.0) == pytest.approx(float(cl_mid[0]), rel=1e-12)
    assert polar_interp.Cd(0.0) == pytest.approx(float(cd_mid[0]), rel=1e-12)
    assert polar_interp.Cm(0.0) == pytest.approx(float(cm_mid[0]), rel=1e-12)

    free_source = _AnalyticSource()
    free_table = build_polar_table(
        free_source,
        "naca 2412",
        [5e5, 1e6],
        alphas,
        flap_deg=[0.0, 10.0],
        x_hinge=0.75,
        workers=1,
    )
    polar_g_inf = table.at(1e6, 0.0, h_over_c=1e3)
    polar_free = free_table.at(1e6, 0.0)
    for deg in alphas:
        cl_g = polar_g_inf.Cl(np.radians(deg))
        cl_f = polar_free.Cl(np.radians(deg))
        assert abs(cl_g - cl_f) < 1e-3


def test_build_polar_table_rejects_source_without_ground_support():
    source = _AnalyticSource()
    with pytest.raises(ValueError, match="does not support ground effect"):
        build_polar_table(
            source,
            "naca 2412",
            [5e5, 1e6],
            [-2, 0, 2],
            h_over_c=[0.2, 0.5],
            workers=1,
        )


def test_polar_table_at_validates_h_over_c():
    source_free = _AnalyticSource()
    table_free = _std_table(source=source_free, workers=1)
    with pytest.raises(ValueError, match="no height axis"):
        table_free.at(1e6, 0.0, h_over_c=0.5)

    source_g = _AnalyticGroundSource()
    table_g = build_polar_table(
        source_g,
        "naca 2412",
        [5e5, 1e6],
        [-2, 0, 2],
        flap_deg=[0.0, 10.0],
        x_hinge=0.75,
        h_over_c=[0.2, 0.5],
        workers=1,
    )
    with pytest.raises(ValueError, match="h_over_c is required"):
        table_g.at(1e6, 0.0)

    with pytest.raises(ValueError, match="outside the table range"):
        table_g.at(1e6, 0.0, h_over_c=0.1)
    with pytest.raises(ValueError, match="outside the table range"):
        table_g.at(1e6, 0.0, h_over_c=0.8)


def test_old_free_air_table_warns_about_circulation_lift_on_load(tmp_path, monkeypatch):
    """An old Ventorum-2D table still loads with the original lift values."""
    from ventorum import panel2d
    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource

    table = _std_table(workers=1)
    monkeypatch.setattr(panel2d, "SOLVER_REVISION", "2026-12-11.1")
    table.source_info = Ventorum2DPolarSource(cache=False).describe()
    path = table.to_npz(tmp_path / "old.npz")
    with pytest.warns(UserWarning, match=r"2026-12-11\.1.*circulation lift.*pressure lift") as caught:
        loaded = PolarTable.from_npz(path)
    assert len(caught) == 1
    np.testing.assert_array_equal(loaded.Cl, table.Cl)
    assert loaded.Cl_circulation is None
    np.testing.assert_array_equal(loaded.at(1e6, 0.0).Cl_data, table.at(1e6, 0.0).Cl_data)


@pytest.mark.parametrize("source,revision,ground,both", [
    ("Ventorum2DPolarSource", "2026-12-12.1", False, False),
    ("Ventorum2DPolarSource", "2026-12-12.10", False, False),
    ("Ventorum2DPolarSource", "unknown", False, False),
    ("Ventorum2DPolarSource", "2026-12-11.1", True, False),
    ("Ventorum2DPolarSource", "2026-12-11.1", False, True),
    ("OtherSource", "2026-12-11.1", False, False),
])
def test_table_load_does_not_infer_an_old_lift_definition(tmp_path, source, revision, ground, both):
    table = (_std_table(source=_AnalyticGroundSource(), h_over_c=[0.5], workers=1)
             if ground else _std_table(workers=1))
    table.source_info = {"source": source, "version": f"ventorum 0.1, solver revision {revision}, fingerprint abc"}
    if both:
        table.Cl_circulation = table.Cl.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loaded = PolarTable.from_npz(table.to_npz(tmp_path / "table.npz"))
    np.testing.assert_array_equal(loaded.Cl, table.Cl)


def test_polar_table_npz_roundtrip_and_backward_compatibility(tmp_path):
    table_free = _std_table(workers=1)
    path_free = tmp_path / "free.npz"
    table_free.to_npz(path_free)
    loaded_free = PolarTable.from_npz(path_free)
    assert loaded_free.h_over_c is None
    assert loaded_free.Cl.ndim == 3
    assert loaded_free.Cd.ndim == 3
    assert loaded_free.Cm.ndim == 3
    assert loaded_free.at(1e6, 0.0).Cl(0.0) == pytest.approx(
        table_free.at(1e6, 0.0).Cl(0.0)
    )

    source_g = _AnalyticGroundSource()
    table_g = build_polar_table(
        source_g,
        "naca 2412",
        [5e5, 1e6],
        [-2, 0, 2],
        flap_deg=[0.0, 10.0],
        x_hinge=0.75,
        h_over_c=[0.2, 0.5, 1.0],
        workers=1,
    )
    path_g = tmp_path / "ground.npz"
    table_g.to_npz(path_g)
    loaded_g = PolarTable.from_npz(path_g)
    assert loaded_g.h_over_c is not None
    assert np.allclose(loaded_g.h_over_c, [0.2, 0.5, 1.0])
    assert loaded_g.Cl.shape == (2, 2, 3, 3)
    assert np.allclose(loaded_g.Cl, table_g.Cl)
    assert np.allclose(loaded_g.Cd, table_g.Cd)
    assert np.allclose(loaded_g.Cm, table_g.Cm)
    assert loaded_g.at(5e5, 0.0, h_over_c=0.3).Cl(0.0) == pytest.approx(
        table_g.at(5e5, 0.0, h_over_c=0.3).Cl(0.0)
    )


def test_table_rejects_bad_ground_axes():
    good = {
        "Re": np.array([5e5, 1e6]),
        "flap_deg": np.array([0.0, 10.0]),
        "alpha_deg": np.array([-2.0, 0.0, 2.0]),
    }
    zeros_4d = np.zeros((2, 2, 2, 3))
    with pytest.raises(ValueError, match="ascending"):
        PolarTable(
            Re=good["Re"],
            flap_deg=good["flap_deg"],
            h_over_c=np.array([0.5, 0.2]),
            alpha_deg=good["alpha_deg"],
            Cl=zeros_4d,
            Cd=zeros_4d,
            Cm=zeros_4d,
        )
    with pytest.raises(ValueError, match="positive"):
        PolarTable(
            Re=good["Re"],
            flap_deg=good["flap_deg"],
            h_over_c=np.array([0.0, 0.5]),
            alpha_deg=good["alpha_deg"],
            Cl=zeros_4d,
            Cd=zeros_4d,
            Cm=zeros_4d,
        )
    with pytest.raises(ValueError, match="shape"):
        PolarTable(
            Re=good["Re"],
            flap_deg=good["flap_deg"],
            h_over_c=np.array([0.2, 0.5]),
            alpha_deg=good["alpha_deg"],
            Cl=np.zeros((2, 2, 3)),
            Cd=np.zeros((2, 2, 3)),
            Cm=np.zeros((2, 2, 3)),
        )



@pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle"])
def test_copy_deepcopy_and_pickle_keep_the_table(how):
    """A table can be copied and pickled (its per-thread store is made again), and the copy gives the same values."""
    import copy
    import pickle

    source = _AnalyticSource(drop={(5e5, 0.0): [8.0]})
    table = _std_table(source=source, workers=1, Re_values=[5e5, 1e6, 2e6])
    table.at(5e5, 0.0)
    assert table.last_dropped == 1
    out = {"copy": copy.copy, "deepcopy": copy.deepcopy,
           "pickle": lambda t: pickle.loads(pickle.dumps(t))}[how](table)
    assert out is not table
    assert out.last_dropped == 0
    assert table.last_dropped == 1
    re_q = float(np.sqrt(5e5 * 1e6))
    a, b = table.at(re_q, 5.0), out.at(re_q, 5.0)
    assert out.last_dropped == table.last_dropped == 1
    assert a.name == b.name
    for got, ref in zip(b.tables(), a.tables()):
        np.testing.assert_array_equal(got, ref)
    np.testing.assert_array_equal(out.Cl, table.Cl)
    assert out.source_info == table.source_info
    if how != "copy":
        out.Cl[0, 0, 0] = 99.0
        assert table.Cl[0, 0, 0] != 99.0


def test_gap_mask_on_a_descending_alpha_axis():
    """A dropped angle inside a table with a non-ascending alpha axis marks the interval that holds it."""
    alpha_asc = np.array([-4.0, -2.0, 0.0, 2.0, 4.0, 6.0])
    cl_asc = 0.11 * alpha_asc
    cl_asc[4] = np.nan  # 4 deg did not converge.
    results = {}
    for order in ("ascending", "descending", "sweep from zero"):
        idx = {"ascending": [0, 1, 2, 3, 4, 5], "descending": [5, 4, 3, 2, 1, 0],
               "sweep from zero": [2, 3, 4, 5, 1, 0]}[order]
        table = PolarTable(
            Re=np.array([1e6]), flap_deg=np.array([0.0]), alpha_deg=alpha_asc[idx],
            Cl=cl_asc[idx][None, None, :], Cd=np.full((1, 1, 6), 0.01), Cm=np.zeros((1, 1, 6)),
        )
        polar = table.at(1e6, 0.0)
        assert table.last_dropped == 1
        # The sorted table is -4, -2, 0, 2, 6 deg: the gap is the last interval (2, 6) deg.
        np.testing.assert_array_equal(polar.gap_mask, [False, False, False, True])
        assert polar.in_gap(np.radians(4.0))
        assert not polar.in_gap(np.radians(-1.0))
        results[order] = polar.tables()
    for order in ("descending", "sweep from zero"):
        for got, ref in zip(results[order], results["ascending"]):
            np.testing.assert_array_equal(got, ref)


def _rated_table():
    """Return a small table with a planted two-solution rating per (Re, flap, alpha) knot."""
    alpha = np.array([0.0, 2.0, 4.0, 6.0])
    shape = (2, 2, alpha.size)
    values = np.broadcast_to(0.1 * alpha, shape).copy()
    ratings = np.full(shape, None, dtype=object)
    ratings[0, 0, 2] = "MODERATE"
    ratings[1, 0, 2] = "UNRELIABLE"
    ratings[0, 1, 1] = "MODERATE"
    return PolarTable(
        Re=np.array([5e5, 1e6]), flap_deg=np.array([0.0, 10.0]), alpha_deg=alpha,
        Cl=values, Cd=values + 0.01, Cm=-0.05 * np.ones(shape),
        two_solution_rating=ratings, source_info={"source": "test"},
    )


def test_polar_table_at_keeps_the_worst_rating_of_the_bracketing_knots():
    """F4: at() carries the worst two-solution rating of the used table corners."""
    table = _rated_table()
    assert table.two_solution_rating.shape == (2, 2, 4)
    low = table.at(5e5, 0.0)
    assert low.two_solution_rating_at(np.radians(4.0)) == "MODERATE"
    high = table.at(1e6, 0.0)
    assert high.two_solution_rating_at(np.radians(4.0)) == "UNRELIABLE"
    # A midpoint query uses all four corners and takes the worst rating.
    mid_re = table.at(float(np.sqrt(5e5 * 1e6)), 5.0)
    assert mid_re.two_solution_rating_at(np.radians(4.0)) == "UNRELIABLE"
    # A zero-weight corner does not spread its rating (Re = 5e5 only uses
    # the low-Re corners, so the UNRELIABLE value at 1e6 is not read).
    low_flap_mid = table.at(5e5, 5.0)
    assert low_flap_mid.two_solution_rating_at(np.radians(4.0)) == "MODERATE"
    # A clean alpha knot gives None.
    assert table.at(1e6, 0.0).two_solution_rating_at(np.radians(6.0)) is None
    table.at(5e5, 0.0)  # a table read does not drop the rating of the table
    assert table.two_solution_rating[0, 0, 2] == "MODERATE"


def test_polar_table_rejects_a_bad_rating_field():
    """F4: the rating array has the table shape and valid rating names."""
    alpha = np.array([0.0, 2.0])
    shape = (2, 2, alpha.size)
    values = np.zeros(shape)
    with pytest.raises(ValueError, match="shape"):
        PolarTable(Re=np.array([5e5, 1e6]), flap_deg=np.array([0.0, 10.0]), alpha_deg=alpha,
                   Cl=values, Cd=values, Cm=values,
                   two_solution_rating=np.full((2, 2, 3), None, dtype=object))
    bad = np.full(shape, None, dtype=object)
    bad[0, 0, 0] = "WRONG"
    with pytest.raises(ValueError, match="two_solution_rating"):
        PolarTable(Re=np.array([5e5, 1e6]), flap_deg=np.array([0.0, 10.0]), alpha_deg=alpha,
                   Cl=values, Cd=values, Cm=values, two_solution_rating=bad)


def test_build_polar_table_keeps_and_extends_the_two_solution_rating():
    """F4: build_polar_table stores the source rating per knot and keeps it on extension."""
    class _RatedSource(_AnalyticSource):
        def _make_polar(self, Re, flap_deg, alphas_deg):
            polar = super()._make_polar(Re, flap_deg, alphas_deg)
            if abs(float(Re) - 1e6) < 1.0 and float(flap_deg) == 0.0:
                ratings = np.full(len(polar.alpha), None, dtype=object)
                ratings[int(np.argmin(np.abs(np.degrees(polar.alpha) - 4.0)))] = "UNRELIABLE"
                polar.two_solution_rating = ratings
            return polar

    table = build_polar_table(_RatedSource(), "naca 0012", [5e5, 1e6], [0.0, 2.0, 4.0, 6.0], workers=1)
    assert table.two_solution_rating.shape == (2, 1, 4)
    assert table.two_solution_rating[1, 0, 2] == "UNRELIABLE"
    assert table.two_solution_rating[0, 0, 2] is None
    row = table.at(1e6, 0.0)
    assert row.two_solution_rating_at(np.radians(4.0)) == "UNRELIABLE"
    mid = table.at(float(np.sqrt(5e5 * 1e6)), 0.0)
    assert mid.two_solution_rating_at(np.radians(4.0)) == "UNRELIABLE"
    assert _std_table(workers=1).two_solution_rating is None
    extended = table._extend(np.array([8.0]))
    assert list(extended.alpha_deg) == [0.0, 2.0, 4.0, 6.0, 8.0]
    assert extended.two_solution_rating[1, 0, 2] == "UNRELIABLE"
    assert extended.at(1e6, 0.0).two_solution_rating_at(np.radians(4.0)) == "UNRELIABLE"


def test_polar_table_npz_roundtrip_keeps_the_two_solution_rating(tmp_path):
    """F4: to_npz/from_npz keep the rating; an old file without it reads None."""
    table = _rated_table()
    path = table.to_npz(tmp_path / "rated.npz")
    loaded = PolarTable.from_npz(path)
    np.testing.assert_array_equal(loaded.two_solution_rating, table.two_solution_rating)
    assert loaded.at(1e6, 0.0).two_solution_rating_at(np.radians(2.0)) == "UNRELIABLE"
    # An old file: the same arrays without the two_solution_rating key.
    stored = np.load(path, allow_pickle=False)
    arrays = {key: stored[key] for key in stored.files if key != "two_solution_rating"}
    stored.close()
    old = tmp_path / "old.npz"
    np.savez(old, **arrays)
    back = PolarTable.from_npz(old)
    assert back.two_solution_rating is None
    assert back.at(1e6, 0.0).two_solution_rating_at(np.radians(2.0)) is None


def test_viscous_table_keeps_the_original_lu_for_low_reynolds_jobs(monkeypatch):
    """A mixed grid must not change the LU thread count for a sensitive polar."""
    import torch

    from ventorum.aero.polar_source_v2d import Ventorum2DPolarSource
    from ventorum.hardware import profile

    source = Ventorum2DPolarSource(cache=False)
    jobs = [(re, None, None) for re in (1e6, 1e5, 2e6, 5e4)]
    old = torch.get_num_threads()
    monkeypatch.setattr(profile, "active_profile", lambda: {"settings": {"panel2d_batch": {"workers": 2, "threads": 1}}})
    calls = {}

    def run(job):
        calls[job[0]] = torch.get_num_threads()
        return None

    assert source._run_panel2d_table(run, jobs, None, 1) == [None] * 4
    assert calls == {1e6: 1, 1e5: old, 2e6: 1, 5e4: old}
    assert torch.get_num_threads() == old
