"""Parity set of the Ventorum-2D viscous solver speed work.

The pinned values are the results of the base implementation for the study
workloads: a single angle, a 17-angle polar, a ground-effect case, a flapped
section, a two-angle slice of the 33-angle polar that includes the failing
24 deg angle, and a 4-case CPU float64 batch. Each test checks Cl, Cd, Cm,
the transition x/c values, the convergence flags, the iteration counters and
the linear-solve counters.

``ROUNDOFF_TOL`` is zero: every result must stay bit-identical. Where a change
permits round-off, the tolerance is set from the measured largest difference
and the counters and flags must stay identical.

The pinned values come from one machine; other BLAS builds can differ in the
last digits. Each workload starts with an empty free-air matrix cache of
:mod:`ventorum.panel2d.coupling`: an entry made earlier in the process outside
the one-thread BLAS context of the solver (for example by
``prepare_case`` in another test) holds an LU factorization from a
multi-threaded BLAS, and the results then differ at round-off level.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from ventorum.panel2d import coupling as cp
from ventorum.panel2d import viscous_numba as vnb

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


@pytest.fixture(autouse=True)
def _empty_free_air_cache():
    """Start each workload with an empty free-air matrix cache (see the module text)."""
    with cp._free_air_lock:
        cp._free_air.clear()
    yield

#: Largest allowed absolute difference of Cl, Cd, Cm and transition x/c [-] beyond round-off.
#: Zero enforces bit-identical results.
ROUNDOFF_TOL = 0.0

PINNED = {
    "visc_single": {
        "Cl": [0.41293573294387065],
        "Cd": [0.007694938973062478],
        "Cm": [0.008703548454803967],
        "xtr": [0.21444685852198136, 0.963599148860388],
        "converged": [True],
        "iterations": [15],
        "newton_iterations": [15],
        "linear_solves": [15],
        "newton_solves": [1],
    },
    "visc_ground": {
        "Cl": [1.0118469683026172],
        "Cd": [0.006467749757523264],
        "Cm": [-0.11638089891487409],
        "xtr": [0.4346018177890271, 1.0],
        "converged": [True],
        "iterations": [11],
        "newton_iterations": [11],
        "linear_solves": [13],
        "newton_solves": [1],
    },
    "visc_polar17": {
        "Cl": [
            -0.18669616544328552, -0.07935956398323402, 0.027446895774326914, 0.13370232643627988, 0.23812731096617226, 0.3410735540912939,
            0.43947791289406984, 0.5713470114690048, 0.711734751664579, 0.796064520364096, 0.8838761590217713, 0.9763365557568946,
            1.0703760836149439, 1.1623102497036133, 1.2513908134346556, 1.3244954897553889, 1.3786504538262327,
        ],
        "Cd": [
            0.007914790403600191, 0.007395958983714127, 0.007014417697629085, 0.006743762097561752, 0.006334643423241592, 0.006114646515292995,
            0.006086619096318946, 0.006725466248865182, 0.007595463657403788, 0.008676361051009877, 0.010221339896988185, 0.01172730391417229,
            0.013146211740534944, 0.014666706896257892, 0.016330140750314033, 0.018484637417054167, 0.021075128129943145,
        ],
        "Cm": [
            -0.0561848611477669, -0.05495748970355172, -0.053691080077172104, -0.05239348553240232, -0.05089118415646729, -0.048821635652199026,
            -0.0451663005152735, -0.04915704669400648, -0.055887363749591065, -0.05055505691728937, -0.046312901355667874, -0.04316849493799213,
            -0.040451535521245655, -0.037592774236952085, -0.03453536438691936, -0.02912370614201873, -0.021511968549491,
        ],
        "xtr": [
            [0.8758839121539578, 0.10998651013275998],
            [0.8234990345772656, 0.17535607608572437],
            [0.7613037105869384, 0.26777251969527177],
            [0.6925943020943579, 0.38761894983123324],
            [0.6258217263445582, 0.588240537193325],
            [0.5598194766732596, 0.7782388545631795],
            [0.5011271392967915, 0.9398655509364879],
            [0.4374138690408679, 0.9922069153011958],
            [0.34721320923422244, 1.0],
            [0.2483426559589002, 1.0],
            [0.1430468879340077, 1.0],
            [0.08011324225956677, 1.0],
            [0.051072999499894245, 1.0],
            [0.036917814451405635, 1.0],
            [0.028228200487925677, 1.0],
            [0.023514919885126453, 1.0],
            [0.020320524064337132, 1.0],
        ],
        "converged": [
            True, True, True, True, True, True,
            True, True, True, True, True, True,
            True, True, True, True, True,
        ],
        "iterations": [
            15, 15, 15, 25, 6, 29,
            46, 11, 13, 14, 16, 16,
            11, 8, 8, 6, 6,
        ],
        "newton_iterations": [
            15, 15, 15, 25, 6, 29,
            46, 11, 13, 14, 16, 16,
            11, 8, 8, 6, 6,
        ],
        "linear_solves": [
            15, 15, 15, 25, 6, 29,
            46, 11, 13, 14, 16, 16,
            11, 8, 8, 6, 6,
        ],
        "newton_solves": [
            1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1,
        ],
    },
    "visc_flapped": {
        "Cl": [1.1398461266459263],
        "Cd": [0.015587883289119222],
        "Cm": [-0.11815240543114058],
        "xtr": [0.13973625364167488, 0.7313339791648669],
        "converged": [True],
        "iterations": [2],
        "newton_iterations": [91],
        "linear_solves": [215],
        "newton_solves": [10],
    },
    "visc_polar33_slice": {
        "Cl": [1.0032033911067342, float("nan")],
        "Cd": [0.2245533486835923, float("nan")],
        "Cm": [-0.07384345465446354, float("nan")],
        "xtr": [
            [0.01062899329116888, 1.0],
            [float("nan"), float("nan")],
        ],
        "converged": [True, False],
        "iterations": [22, 27],
        "newton_iterations": [424, 538],
        "linear_solves": [495, 920],
        "newton_solves": [25, 31],
    },
    "visc_batch4": {
        "Cl": [0.027446895755890113, 0.8838761590200964, -0.20830945393056577, 0.6768288398627486],
        "Cd": [0.007014417696969027, 0.010221339897060056, 0.006322609637127649, 0.010152898834910043],
        "Cm": [-0.05369108007347943, -0.046312901355390276, -0.003829845452484522, -0.0007076224241779306],
        "xtr": [0.761303710586632, 0.26777251968789084, 0.1430468879342809, 1.0, 0.8358299857440945, 0.4270162115454621, 0.07073570392304131, 0.9904221599427159],
        "converged": [True, True, True, True],
        "iterations": [27, 10, 31, 31],
        "newton_iterations": [104, 10, 194, 31],
        "linear_solves": [122, 10, 194, 39],
        "newton_solves": [3, 1, 5, 2],
    },
}

FLOAT_KEYS = ("Cl", "Cd", "Cm", "xtr")
INT_KEYS = ("iterations", "newton_iterations", "linear_solves", "newton_solves")


def _scalar_like(v):
    a = np.asarray(v)
    if a.ndim == 0:
        return [a.item()]
    return a.tolist()


def summarize(result):
    """Return the parity summary dictionary of a result object."""
    out = {}
    for key, attr in (("Cl", "Cl"), ("Cd", "Cd"), ("Cm", "Cm"), ("xtr", "transition_positions"),
                      ("converged", "converged"), ("iterations", "iterations"),
                      ("newton_iterations", "newton_iterations"), ("linear_solves", "linear_solves"),
                      ("newton_solves", "newton_solves")):
        val = getattr(result, attr)
        if key == "xtr":
            val = np.asarray(val, dtype=float).tolist()
        else:
            val = _scalar_like(val)
        out[key] = val
    return out


def run_workload(name):
    """Run one parity workload and return its summary."""
    from ventorum.airfoil import airfoil
    from ventorum.panel2d.viscous import solve_viscous
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "visc_single":
            return summarize(solve_viscous(airfoil("0012", n_points=161), 4.0, 1e6))
        if name == "visc_polar17":
            return summarize(solve_viscous(airfoil("2412", n_points=161), np.arange(-4.0, 12.5, 1.0), 1e6))
        if name == "visc_polar33_slice":
            return summarize(solve_viscous(airfoil("2412", n_points=161), np.array([23.0, 24.0]), 1e6))
        if name == "visc_ground":
            return summarize(solve_viscous(airfoil("4412", n_points=161), 4.0, 1e6, height=0.2))
        if name == "visc_flapped":
            sec = airfoil("2412", n_points=161).with_flap(x_hinge=0.75, deflection=10.0, y_hinge=0.5)
            return summarize(solve_viscous(sec, 4.0, 1e6))
        if name == "visc_batch4":
            from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch
            alphas = np.array([-2.0, 6.0])
            cases = [ViscousCase(coordinates=airfoil(code, n_points=161), alpha=float(a), Re=1e6)
                     for code in ("2412", "0012") for a in alphas]
            res = solve_viscous_batch(cases, device="cpu", dtype="float64")
            out = {k: [] for k in FLOAT_KEYS + ("converged",) + INT_KEYS}
            for r in res:
                s = summarize(r)
                for k in out:
                    out[k].extend(s[k])
            return out
    raise KeyError(name)


def assert_parity(actual, expected, tol=ROUNDOFF_TOL):
    """Check the summary against the pinned values; counters and flags are exact."""
    assert actual["converged"] == expected["converged"]
    for key in INT_KEYS:
        assert actual[key] == expected[key], key
    for key in FLOAT_KEYS:
        a = np.asarray(actual[key], dtype=float)
        b = np.asarray(expected[key], dtype=float)
        assert a.shape == b.shape, key
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        keep = ~np.isnan(b)
        if tol == 0.0:
            assert np.array_equal(a[keep], b[keep]), key
        else:
            assert np.max(np.abs(a[keep] - b[keep]), initial=0.0) <= tol, key


def test_workload_parity_single():
    """Single-angle parity at the base commit."""
    assert_parity(run_workload("visc_single"), PINNED["visc_single"])


def test_workload_parity_ground():
    """Ground-effect parity at the base commit."""
    assert_parity(run_workload("visc_ground"), PINNED["visc_ground"])


def test_workload_parity_polar17():
    """17-angle polar parity at the base commit."""
    assert_parity(run_workload("visc_polar17"), PINNED["visc_polar17"])


def test_workload_parity_batch4():
    """4-case CPU float64 batch parity at the base commit."""
    assert_parity(run_workload("visc_batch4"), PINNED["visc_batch4"])


@pytest.mark.slow
def test_workload_parity_flapped():
    """Flapped-section parity at the base commit (Levenberg-Marquardt fallbacks)."""
    assert_parity(run_workload("visc_flapped"), PINNED["visc_flapped"])


@pytest.mark.slow
def test_workload_parity_polar33_slice():
    """Two-angle high-alpha slice with the failing 24 deg angle at the base commit."""
    assert_parity(run_workload("visc_polar33_slice"), PINNED["visc_polar33_slice"])
