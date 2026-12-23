"""Parity set of the Ventorum-2D viscous solver speed work.

The pinned values are the results of the base implementation for the study
workloads: a single angle, a 17-angle polar, a ground-effect case, a flapped
section, a two-angle slice of the 33-angle polar that includes the failing
24 deg angle, a 4-case CPU float64 batch, the 23.5 deg angle of the live polar
on a 121-point NACA 2412, NACA 4412 at Re 3e6 and 4 deg, and a CUDA float32
batch case. Each test checks Cl, Cd, Cm, the transition x/c values, the
convergence flags, the iteration counters, the linear-solve counters and the
reason strings.

The comparison is bitwise on the platform that recorded the values
(``PINNED_PLATFORM``, see ``parity_platform``): ``ROUNDOFF_TOL`` is zero, so
every result must stay bit-identical. A change that reorders floating-point
operations is not part of this set.

The pinned values come from one platform; other CPUs, BLAS builds and
compilers differ in the last digits (on the Linux and Windows runners of the
CI, Cl of the single angle differs by about 2e-15 relative). On another
platform the floating values have the relative tolerance ``PORTABLE_RTOL``
with the absolute floor ``PORTABLE_ATOL``. The flags, the counters and the
reason strings stay exact, except for the workloads of ``NEAR_FAILURE``
(see there). Each workload starts with an empty free-air matrix cache of
:mod:`ventorum.panel2d.coupling`: an entry made earlier in the process outside
the one-thread BLAS context of the solver (for example by
``prepare_case`` in another test) holds an LU factorization from a
multi-threaded BLAS, and the results then differ at round-off level.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from parity_platform import on_recording_platform, platform_key

from ventorum.panel2d import coupling as cp
from ventorum.panel2d import viscous_numba as vnb

pytestmark = pytest.mark.skipif(not vnb.HAVE_NUMBA, reason="Numba is not available")


@pytest.fixture(autouse=True)
def _empty_free_air_cache():
    """Start each workload with an empty free-air matrix cache (see the module text)."""
    with cp._free_air_lock:
        cp._free_air.clear()
    yield


def _cuda_available():
    """Return True when torch sees a CUDA device."""
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


#: Largest allowed absolute difference of Cl, Cd, Cm and transition x/c [-] beyond round-off.
#: Zero enforces bit-identical results.
ROUNDOFF_TOL = 0.0

#: Platform key of the pinned values (see ``parity_platform.platform_key``).
PINNED_PLATFORM = {
    "blas": "scipy-openblas 0.3.34.0.0",
    "isa": "avx2",
    "machine": "amd64",
    "numba": "0.68",
    "numpy": "2.5",
    "platform": "win32",
    "python": "3.12",
    "scipy": "1.18",
}

#: Relative tolerance of Cl, Cd, Cm and transition x/c [-] on another platform.
#: The Newton solves stop at a residual far below 1e-9, and the last bits of the
#: matrix move the solution by the condition number times 1e-16. The CI runners
#: show 2e-15 for a converged angle. A sign flip or a dropped term moves a
#: coefficient by 1e-3 or more.
PORTABLE_RTOL = 1e-9

#: Absolute floor of the floating values [-] on another platform.
PORTABLE_ATOL = 1e-12

#: Relative tolerance of the floating values of a workload of ``NEAR_FAILURE`` [-].
#: Such a solve ends after many Newton iterations and fallbacks, and its last
#: bits depend on the path, so its solution has only the accuracy of the stop
#: criterion.
NEAR_FAILURE_RTOL = 1e-6

#: Workloads that end near the failure of the solver (Levenberg-Marquardt
#: fallbacks, a failing angle, or 300 Newton iterations beside a failing
#: neighbour). On another platform their counters and reason strings are not
#: compared, and the entries that did not converge in the pinned set are not
#: compared at all. The entries that converged must still converge.
#: ``visc_4412_re3e6_4`` converges after 236 Newton iterations in 11 Newton
#: solves (restarts). Its Newton counter is 234 on the Windows CI runner and
#: 234 or 235 on this machine with an emulated older CPU (OpenBLAS core type
#: Sandybridge or Prescott, Numba for a generic CPU); its floats differ there
#: by at most 2e-14 relative.
NEAR_FAILURE = frozenset({"visc_flapped", "visc_polar33_slice", "visc_high_alpha_235", "visc_4412_re3e6_4"})

#: Relative tolerance of the single-precision CUDA workload on another platform [-].
CUDA_FLOAT32_RTOL = 1e-3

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
        "reason": "converged",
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
        "reason": "converged",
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
        "reason": ["converged", "converged", "converged", "converged", "converged", "converged", "converged",
                   "converged", "converged", "converged", "converged", "converged", "converged", "converged",
                   "converged", "converged", "converged"],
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
        "reason": ("converged; wake-weight continuation: the solves with the length weights of the interior wake stations "
                   "did not converge; the angle was solved with the mean weights at the first interior wake station, and the "
                   "solve with the length weights from that solution converged"),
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
        "reason": [
            ("converged. Local station discretization uncertainty for all nodes and node 91 omitted (constrained "
             "comparison, |dCl| = 7.75729e-07, |dCd| = 2.66193e-07, |dCm| = 1.75772e-07). Refine the mesh."),
            ("stagnation: the smallest residual did not fall by the factor 0.5 in 12 Newton iterations on the same "
             "structure (largest residual 1.574e-03); work budget of 250 Newton iterations per angle used up; "
             "continuation path: continuation step 14 of 14, from 22.13 deg to 24 deg did not converge: stagnation: "
             "the smallest residual did not fall by the factor 0.5 in 12 Newton iterations on the same structure "
             "(largest residual 1.574e-03)"),
        ],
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
        "reason": [
            "converged",
            "converged",
            "converged",
            ("converged. Local station discretization uncertainty for all nodes and node 85 omitted (constrained "
             "comparison, |dCl| = 1.92417e-06, |dCd| = 3.00156e-09, |dCm| = 2.93676e-07). Refine the mesh."),
        ],
    },
    "visc_high_alpha_235": {
        "Cl": [1.105584026849665],
        "Cd": [0.19457873980120746],
        "Cm": [-0.059344860541118594],
        "xtr": [0.009681455608120426, 1.0],
        "converged": [True],
        "iterations": [9],
        "newton_iterations": [318],
        "linear_solves": [374],
        "newton_solves": [19],
        "reason": "converged",
    },
    "visc_4412_re3e6_4": {
        "Cl": [0.9192336514215701],
        "Cd": [0.006171490728732836],
        "Cm": [-0.10099534648280431],
        "xtr": [0.3480377075844189, 1.0],
        "converged": [True],
        "iterations": [18],
        "newton_iterations": [236],
        "linear_solves": [264],
        "newton_solves": [11],
        "reason": "converged",
    },
    "visc_batch_cuda32": {
        "Cl": [0.5535980579561186],
        "Cd": [0.011530096343867003],
        "Cm": [0.001980340715116226],
        "xtr": [0.1, 0.1],
        "converged": [True],
        "iterations": [18],
        "newton_iterations": [18],
        "linear_solves": [39],
        "newton_solves": [1],
        "reason": "converged. Float32 tolerance floor: the requested tol = 1e-06 is below the measured float32 residual floor 2e-06; the stop tests use the floor",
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
    reason = result.reason
    out["reason"] = reason if isinstance(reason, str) else [str(r) for r in reason]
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
        if name == "visc_high_alpha_235":
            return summarize(solve_viscous(airfoil("2412", n_points=121), 23.5, 1e6))
        if name == "visc_4412_re3e6_4":
            return summarize(solve_viscous(airfoil("4412", n_points=161), 4.0, 3e6))
        if name == "visc_batch_cuda32":
            from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch
            cases = [ViscousCase(coordinates=airfoil("0012", n_points=161), alpha=5.0, Re=1e6, xtr=(0.1, 0.1))]
            return summarize(solve_viscous_batch(cases, device="cuda", dtype="float32")[0])
        if name == "visc_batch4":
            from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch
            alphas = np.array([-2.0, 6.0])
            cases = [ViscousCase(coordinates=airfoil(code, n_points=161), alpha=float(a), Re=1e6)
                     for code in ("2412", "0012") for a in alphas]
            res = solve_viscous_batch(cases, device="cpu", dtype="float64")
            out = {k: [] for k in FLOAT_KEYS + ("converged", "reason") + INT_KEYS}
            for r in res:
                s = summarize(r)
                for k in out:
                    val = s[k]
                    if k == "reason" and isinstance(val, str):
                        val = [val]
                    out[k].extend(val)
            return out
    raise KeyError(name)


def assert_parity(actual, expected, tol=ROUNDOFF_TOL, name=None):
    """Check the summary against the pinned values.

    On the recording platform the counters, flags and reasons are exact and the
    floats are bitwise (for ``tol`` zero). On another platform the floats have
    ``PORTABLE_RTOL`` (see the module text for ``NEAR_FAILURE`` and the CUDA
    workload).
    """
    if not on_recording_platform(PINNED_PLATFORM):
        return _assert_portable(actual, expected, name)
    assert actual["converged"] == expected["converged"]
    assert actual["reason"] == expected["reason"]
    for key in INT_KEYS:
        assert actual[key] == expected[key], key
    for key in FLOAT_KEYS:
        a = np.asarray(actual[key], dtype=float)
        b = np.asarray(expected[key], dtype=float)
        assert a.shape == b.shape, key
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        keep = ~np.isnan(b)
        if tol == 0.0:
            # Bitwise: the same bits, also for a signed zero.
            assert np.array_equal(np.ascontiguousarray(a[keep]).view(np.uint64),
                                  np.ascontiguousarray(b[keep]).view(np.uint64)), key
        else:
            assert np.max(np.abs(a[keep] - b[keep]), initial=0.0) <= tol, key


def _assert_portable(actual, expected, name):
    """Check the summary on a platform other than the recording platform.

    Counters, flags and reasons are exact, except for a workload of
    ``NEAR_FAILURE``. There the counters and the reasons are skipped, and the
    floats of the entries that did not converge in the pinned set are skipped.
    The pinned entries that converged must converge, and their floats have
    ``NEAR_FAILURE_RTOL``. The float32 CUDA workload has ``CUDA_FLOAT32_RTOL``.
    """
    near = name in NEAR_FAILURE
    rtol = PORTABLE_RTOL
    if near:
        rtol = NEAR_FAILURE_RTOL
    elif name == "visc_batch_cuda32":
        rtol = CUDA_FLOAT32_RTOL
    pinned_ok = np.asarray(expected["converged"], dtype=bool)
    got_ok = np.asarray(actual["converged"], dtype=bool)
    assert got_ok.shape == pinned_ok.shape
    if near:
        assert np.all(got_ok[pinned_ok]), "an angle that converged in the pinned set did not converge"
    else:
        assert np.array_equal(got_ok, pinned_ok)
        assert actual["reason"] == expected["reason"]
        for key in INT_KEYS:
            assert actual[key] == expected[key], key
    n = pinned_ok.size
    for key in FLOAT_KEYS:
        a = np.asarray(actual[key], dtype=float)
        b = np.asarray(expected[key], dtype=float)
        assert a.shape == b.shape, key
        a, b = a.ravel(), b.ravel()
        # Entries run along the first axis (xtr has two values per angle).
        if near:
            rows = np.repeat(pinned_ok, a.size // n)
            a, b = a[rows], b[rows]
        assert np.array_equal(np.isnan(a), np.isnan(b)), key
        keep = ~np.isnan(b)
        err = np.abs(a[keep] - b[keep])
        assert np.all(err <= rtol * np.abs(b[keep]) + PORTABLE_ATOL), (key, float(np.max(err, initial=0.0)))


def test_workload_parity_single():
    """Single-angle parity at the base commit."""
    assert_parity(run_workload("visc_single"), PINNED["visc_single"], name="visc_single")


def test_workload_parity_ground():
    """Ground-effect parity at the base commit."""
    assert_parity(run_workload("visc_ground"), PINNED["visc_ground"], name="visc_ground")


def test_workload_parity_polar17():
    """17-angle polar parity at the base commit."""
    assert_parity(run_workload("visc_polar17"), PINNED["visc_polar17"], name="visc_polar17")


def test_workload_parity_batch4():
    """4-case CPU float64 batch parity at the base commit."""
    assert_parity(run_workload("visc_batch4"), PINNED["visc_batch4"], name="visc_batch4")


@pytest.mark.slow
def test_workload_parity_flapped():
    """Flapped-section parity at the base commit (Levenberg-Marquardt fallbacks)."""
    assert_parity(run_workload("visc_flapped"), PINNED["visc_flapped"], name="visc_flapped")


@pytest.mark.slow
def test_workload_parity_polar33_slice():
    """Two-angle high-alpha slice with the failing 24 deg angle at the base commit."""
    assert_parity(run_workload("visc_polar33_slice"), PINNED["visc_polar33_slice"], name="visc_polar33_slice")


def test_workload_parity_high_alpha_235():
    """The 23.5 deg angle of the live 121-point 2412 polar (the failing angle of V1)."""
    assert_parity(run_workload("visc_high_alpha_235"), PINNED["visc_high_alpha_235"], name="visc_high_alpha_235")


def test_workload_parity_4412_re3e6():
    """NACA 4412 at Re 3e6 and 4 deg."""
    assert_parity(run_workload("visc_4412_re3e6_4"), PINNED["visc_4412_re3e6_4"], name="visc_4412_re3e6_4")


@pytest.mark.slow
@pytest.mark.skipif(not _cuda_available(), reason="CUDA is not available")
def test_workload_parity_batch_cuda32():
    """CUDA float32 batch case: 0012 with a forced transition at 5 deg."""
    assert_parity(run_workload("visc_batch_cuda32"), PINNED["visc_batch_cuda32"], name="visc_batch_cuda32")


def _perturbed(summary, rel):
    """Return a copy of a pinned summary with every float moved by the relative amount *rel*."""
    out = {k: (list(v) if isinstance(v, list) else v) for k, v in summary.items()}
    for key in FLOAT_KEYS:
        out[key] = [(x * (1.0 + rel) if isinstance(x, float) else x) for x in out[key]]
    return out


def test_portable_check_accepts_round_off_and_refuses_a_real_change(monkeypatch):
    """Off the recording platform, round-off passes. A changed result, flag or counter fails.

    The change of 1e-14 relative is the size of the difference of the CI
    runners (2e-15 for Cl of the single angle). A changed sign of Cm, a
    changed counter, a changed flag and a dropped term (Cd = 0) must fail.
    """
    monkeypatch.setattr("test_panel2d_speed_parity.PINNED_PLATFORM", {"platform": "other"})
    for name in ("visc_single", "visc_polar17", "visc_batch4", "visc_flapped", "visc_polar33_slice"):
        pinned = PINNED[name]
        assert_parity(_perturbed(pinned, 1e-14), pinned, name=name)
        changed = _perturbed(pinned, 0.0)
        changed["Cm"] = [-x for x in changed["Cm"]]
        with pytest.raises(AssertionError):
            assert_parity(changed, pinned, name=name)
        changed = _perturbed(pinned, 0.0)
        changed["Cd"] = [0.0 for _ in changed["Cd"]]
        with pytest.raises(AssertionError):
            assert_parity(changed, pinned, name=name)
    pinned = PINNED["visc_single"]
    changed = _perturbed(pinned, 0.0)
    changed["iterations"] = [pinned["iterations"][0] + 1]
    with pytest.raises(AssertionError):
        assert_parity(changed, pinned, name="visc_single")
    changed = _perturbed(pinned, 0.0)
    changed["converged"] = [False]
    with pytest.raises(AssertionError):
        assert_parity(changed, pinned, name="visc_single")
    # A workload near a failure skips its counters and reasons and the angle that failed, not the others.
    pinned = PINNED["visc_polar33_slice"]
    changed = _perturbed(pinned, 1e-9)
    changed["iterations"] = [x + 3 for x in changed["iterations"]]
    changed["reason"] = ["other text", "other text"]
    changed["Cl"] = [changed["Cl"][0], 123.0]    # the failed angle of the pinned set
    assert_parity(changed, pinned, name="visc_polar33_slice")
    changed["converged"] = [False, False]        # the angle that converged must converge
    with pytest.raises(AssertionError):
        assert_parity(changed, pinned, name="visc_polar33_slice")


def test_recording_platform_keeps_the_bitwise_check(monkeypatch):
    """On the recording platform, a change of the last bit fails."""
    monkeypatch.setattr("test_panel2d_speed_parity.PINNED_PLATFORM", platform_key())
    pinned = PINNED["visc_single"]
    assert_parity(_perturbed(pinned, 0.0), pinned, name="visc_single")
    with pytest.raises(AssertionError):
        assert_parity(_perturbed(pinned, 1e-15), pinned, name="visc_single")
