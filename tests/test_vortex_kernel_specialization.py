# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Parity tests of the specialized bent-horseshoe vortex kernel.

The specialized kernel of ``ventorum.aero.vortex_numba`` handles a horseshoe
with no leg node, no leg chain and one core group. It shares the norms of the
trailing-edge points between the chordwise legs and the wake rays. Its output
must be bit-identical to the generic kernel, and the dispatch must keep the
generic kernel for a set with nodes, chains or several core groups.
"""

from __future__ import annotations

import sys

import numpy as np
import pytest

import ventorum as vt
from ventorum.aero import vortex as V
from ventorum.aero import vortex_numba as nb
from ventorum.aero.system import UnknownMap, build_sources, make_ground_plane, panel_targets
from ventorum.geometry.lattice import build_lattice

VLM_SETTINGS = vt.SolverSettings(n_panels=8, n_chord=3)


@pytest.fixture
def numpy_backend():
    old = V._kernel_backend
    yield
    V.set_kernel_backend(old)


def _wing() -> vt.LiftingSurface:
    return vt.LiftingSurface(name="wing", semi_span=4.0,
                             sections=[vt.WingSection(y_frac=0.0, chord=1.2),
                                       vt.WingSection(y_frac=1.0, chord=0.6)])


def _wing_and_tail() -> vt.Aircraft:
    tail = vt.LiftingSurface(name="tail", semi_span=1.2, position=np.array([3.5, 0.0, 0.2]),
                             sections=[vt.WingSection(y_frac=0.0, chord=0.5),
                                       vt.WingSection(y_frac=1.0, chord=0.4)])
    return vt.Aircraft(surfaces=[_wing(), tail])


def _pack_case(lat, *, ground=None, targets=True, kink=False, chain=False):
    """Pack one kernel case from a lattice: flat arrays, target data and leg data.

    *kink* adds a synthetic node at the middle of each leg, and *chain* marks
    every second leg as a chain, when the lattice has none.
    """
    n = lat.n_panels
    umap = UnknownMap(np.arange(n), np.arange(n), False)
    src = build_sources(lat, np.array([1.0, 0.0, 0.05]), umap, ground)
    tg = panel_targets(lat, umap.unknown_panels) if targets else None
    if kink and src.a_kink is None:
        src = V.HorseshoeSet(
            a=src.a, b=src.b, a_te=src.a_te, b_te=src.b_te, wake_dir=src.wake_dir,
            rc=src.rc, sign=src.sign, column=src.column, group=src.group,
            a_kink=0.5 * (src.a_te + src.a), b_kink=0.5 * (src.b + src.b_te))
    if chain and src.leg_next is None:
        flags = np.zeros(src.n, dtype=bool)
        flags[::2] = True
        src = V.HorseshoeSet(
            a=src.a, b=src.b, a_te=src.a_te, b_te=src.b_te, wake_dir=src.wake_dir,
            rc=src.rc, sign=src.sign, column=src.column, group=src.group,
            a_kink=(src.a_kink if src.a_kink is not None else src.a_te),
            b_kink=(src.b_kink if src.b_kink is not None else src.b_te),
            leg_next=flags)
    a, b, a_te, b_te, d, rc2, grp, sign = nb.pack_sources(src)
    gamma = np.linspace(0.5, 2.0, int(umap.n))
    return {
        "P": np.ascontiguousarray(lat.cp, dtype=float),
        "Pv": np.ascontiguousarray(lat.force_points, dtype=float),
        "normals": np.ascontiguousarray(lat.normal_bc, dtype=float),
        "a": a, "b": b, "a_te": a_te, "b_te": b_te, "d": d, "rc2": rc2, "grp": grp,
        "sign": sign, "column": np.ascontiguousarray(src.column, dtype=np.int64),
        "n_unknowns": int(umap.n), "gamma": gamma, "g_src": gamma[src.column] * src.sign,
        "tg_group": nb.pack_targets(lat.cp.shape[0], src, tg)[0],
        "tg_rc2": nb.pack_targets(lat.cp.shape[0], src, tg)[1],
        "use_tg": bool(nb.pack_targets(lat.cp.shape[0], src, tg)[2]),
        "kin": nb._kink_args(src.a_te, src.b_te, *nb.pack_kinks(src)),
    }


def _case_matrix() -> dict:
    """Build the cases: direct, targets, ground, several groups, kink and chain."""
    lat = build_lattice(vt.Aircraft(surfaces=[_wing()]), VLM_SETTINGS, collocation="vlm")
    ground = make_ground_plane(lat, 0.8, np.radians(4.0), 0.0, np.radians(2.0), height_ref="min")
    lat_wt = build_lattice(_wing_and_tail(), VLM_SETTINGS, collocation="vlm")
    camber = build_lattice(vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="w", semi_span=4.0,
        sections=[vt.WingSection(y_frac=0.0, chord=1.0, shape="6409"),
                  vt.WingSection(y_frac=1.0, chord=1.0, shape="6409")])]),
        vt.SolverSettings(n_panels=8, n_chord=5, chord_spacing="uniform"), n_chord=5)
    return {
        "direct": _pack_case(lat, targets=False),
        "targets_one_group": _pack_case(lat, targets=True),
        "ground_images": _pack_case(lat, ground=ground, targets=False),
        "ground_with_targets": _pack_case(lat, ground=ground, targets=True),
        "several_groups": _pack_case(lat_wt, targets=True),
        "kink_and_chain": _pack_case(camber, targets=False),
        "synthetic_kink": _pack_case(lat, targets=False, kink=True),
        "synthetic_chain": _pack_case(lat, targets=False, chain=True),
    }


CASES = _case_matrix()

# The cases that may take the specialized path (no node, no chain, one core
# group). The other cases must keep the generic path.
SPECIALIZED_CASES = ("direct", "targets_one_group", "ground_images", "ground_with_targets")


def _same_bits(x, y) -> bool:
    """Return True if the two arrays have the same shape and the same bits.

    ``np.array_equal`` treats -0.0 as equal to 0.0; this comparison of the
    raw bit patterns does not.
    """
    x = np.ascontiguousarray(x, dtype=np.float64)
    y = np.ascontiguousarray(y, dtype=np.float64)
    return x.shape == y.shape and bool(np.array_equal(x.view(np.uint64), y.view(np.uint64)))


def _is_direct_case(case: dict) -> bool:
    """Return True if the sources map to their own unknowns with unit sign."""
    n = case["a"].shape[0]
    return (case["n_unknowns"] == n and np.array_equal(case["column"], np.arange(n))
            and bool(np.all(case["sign"] == 1.0)))


def _check_path(counter, specialized: bool):
    """Assert the recorded path: the specialized bent path, or the generic path."""
    assert counter[0] == 0  # no case of the matrix is straight
    if specialized:
        assert counter[1] == 1  # the specialized bent path ran
        assert counter[2] == 0
    else:
        assert counter[1] == 0  # the specialized path did not run
        assert counter[2] == 1


def _counter():
    """Return an int64 counter of the kernel paths: 0 straight, 1 specialized, 2 generic."""
    return np.zeros(3, dtype=np.int64)


def _run_single(name: str, case: dict, parts: int, force_generic: bool, counter=None):
    kin = case["kin"]
    a, b, a_te, b_te, d, rc2, grp = (case["a"], case["b"], case["a_te"], case["b_te"],
                                    case["d"], case["rc2"], case["grp"])
    if name == "induced":
        return nb._induced_velocity_kernel_k(
            case["Pv"], a, b, a_te, b_te, d, rc2, grp, case["g_src"], case["tg_group"], case["tg_rc2"],
            case["use_tg"], parts, *kin, force_generic, counter)
    if name == "normal":
        return nb._normal_influence_kernel_k(
            case["P"], case["normals"], a, b, a_te, b_te, d, rc2, grp, case["sign"], case["column"],
            case["n_unknowns"], case["tg_group"], case["tg_rc2"], case["use_tg"], parts, *kin, force_generic,
            counter)
    if name == "tensor":
        return nb._velocity_tensor_kernel_k(
            case["P"], a, b, a_te, b_te, d, rc2, grp, case["sign"], case["tg_group"], case["tg_rc2"],
            case["use_tg"], parts, *kin, force_generic, counter)
    if name == "unknowns":
        return nb._velocity_unknowns_kernel_k(
            case["P"], a, b, a_te, b_te, d, rc2, grp, case["sign"], case["column"], case["n_unknowns"],
            case["tg_group"], case["tg_rc2"], case["use_tg"], parts, *kin, force_generic, counter)
    raise ValueError(name)


def _run_batch(case: dict, parts: int, force_generic: bool, counter=None):
    ro = nb._read_only
    kin = case["kin"]
    d = np.ascontiguousarray(np.stack([case["d"], case["d"] + np.array([0.0, 0.1, 0.05])]))
    d[1] /= np.linalg.norm(d[1], axis=1)[:, None]
    g = np.ascontiguousarray(np.stack([case["g_src"], 2.0 * case["g_src"]]))
    return nb._induced_velocity_batch_kernel_k(
        ro(case["Pv"]), ro(case["a"]), ro(case["b"]), ro(case["a_te"]), ro(case["b_te"]), ro(d),
        ro(case["rc2"]), ro(case["grp"], np.int64), ro(g), ro(case["tg_group"], np.int64),
        ro(case["tg_rc2"]), case["use_tg"], parts, ro(kin[0]), ro(kin[1]), kin[2], ro(kin[3]),
        ro(kin[4]), ro(kin[5], np.int8), kin[6], force_generic, counter)


def _run_cython(case: dict, parts: int, force_generic: bool, counter=None):
    cy = pytest.importorskip("ventorum.aero.vortex_cython")
    kin = case["kin"]
    common = (case["a"], case["b"], case["a_te"], case["b_te"], case["d"], case["rc2"], case["grp"])
    g_src = np.ascontiguousarray(case["g_src"], dtype=float)
    kw = {}
    if kin[2]:
        kw.update(a_kink=kin[0], b_kink=kin[1])
    if kin[6]:
        kw.update(a_end=kin[3], b_end=kin[4], leg_next=kin[5])
    return cy.induced_velocity_kernel(
        case["Pv"], *common, g_src, case["tg_group"], case["tg_rc2"], case["use_tg"], parts, 1,
        force_generic=force_generic, debug_counter=counter, **kw)


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("parts", [0, 1, 2])
@pytest.mark.parametrize("kernel", ["induced", "normal", "tensor", "unknowns"])
def test_fast_path_is_bit_identical_to_the_generic_kernel(kernel, parts, case_name):
    """The specialized path (when the conditions hold) gives the bits of the generic path."""
    case = CASES[case_name]
    fast = _run_single(kernel, case, parts, False)
    generic = _run_single(kernel, case, parts, True)
    assert fast.shape == generic.shape
    assert _same_bits(fast, generic)


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("parts", [0, 1, 2])
def test_batched_kernel_is_bit_identical_to_the_generic_kernel(parts, case_name):
    """The batched specialized path gives the bits of the batched generic path."""
    case = CASES[case_name]
    assert _same_bits(_run_batch(case, parts, False), _run_batch(case, parts, True))


#: True where the Cython extension is built by MSVC (Windows). There the two
#: Cython paths do the same floating-point operations in the same order, and the
#: comparison is bitwise (checked on this machine and on the Windows CI runner).
#: GCC (Linux) can compile the two paths to a different order or contraction of
#: the operations, so the paths can differ in the last bits.
CYTHON_BITWISE = sys.platform == "win32"

#: Relative tolerance of the two Cython paths where the comparison is not bitwise
#: [-], times the largest magnitude of the generic output. It is the round-off
#: tolerance of the cross-backend kernel comparisons of the batched sweep tests.
CYTHON_PORTABLE_RTOL = 1e-13


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("parts", [0, 1, 2])
def test_cython_fast_path_is_bit_identical_to_the_generic_kernel(parts, case_name):
    """The specialized Cython induced-velocity path gives the bits of the generic path.

    The comparison is bitwise for an MSVC build (``CYTHON_BITWISE``) and to
    round-off (``CYTHON_PORTABLE_RTOL``) for another compiler. The message
    gives the largest difference, so a CI log shows its size.
    """
    case = CASES[case_name]
    fast = np.asarray(_run_cython(case, parts, False), dtype=np.float64)
    generic = np.asarray(_run_cython(case, parts, True), dtype=np.float64)
    assert fast.shape == generic.shape
    if CYTHON_BITWISE:
        assert _same_bits(fast, generic)
        return
    scale = max(float(np.max(np.abs(generic), initial=0.0)), 1e-300)
    worst = float(np.max(np.abs(fast - generic), initial=0.0))
    assert worst <= CYTHON_PORTABLE_RTOL * scale, (
        f"largest difference {worst:.3e} against scale {scale:.3e} (relative {worst / scale:.3e})")


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("parts", [0, 1, 2])
@pytest.mark.parametrize("kernel", ["induced", "normal", "tensor", "unknowns"])
def test_numba_takes_the_specialized_path_only_when_it_can(kernel, parts, case_name):
    """The specialized path runs in the intended cases and not with nodes, chains or many groups."""
    case = CASES[case_name]
    counter = _counter()
    _run_single(kernel, case, parts, False, counter)
    # The unknowns kernel writes a direct column only; it folds otherwise.
    expected = case_name in SPECIALIZED_CASES and (kernel != "unknowns" or _is_direct_case(case))
    _check_path(counter, expected)


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("parts", [0, 1, 2])
def test_batched_kernel_takes_the_specialized_path_only_when_it_can(parts, case_name):
    """The batched kernel records the same path decisions as the single kernel."""
    counter = _counter()
    _run_batch(CASES[case_name], parts, False, counter)
    _check_path(counter, case_name in SPECIALIZED_CASES)


@pytest.mark.parametrize("case_name", list(CASES))
@pytest.mark.parametrize("parts", [0, 1, 2])
def test_cython_takes_the_specialized_path_only_when_it_can(parts, case_name):
    """The Cython specialized loop runs in the intended cases and not with nodes, chains or many groups."""
    counter = _counter()
    _run_cython(CASES[case_name], parts, False, counter)
    _check_path(counter, case_name in SPECIALIZED_CASES)


@pytest.mark.parametrize("case_name", ["direct", "targets_one_group", "ground_images",
                                      "several_groups", "kink_and_chain"])
def test_numba_backend_equals_numpy_on_the_cases(numpy_backend, case_name):
    """The backend with the specialized path agrees with the numpy reference (1e-12)."""
    case = CASES[case_name]
    hs = _source_set(case)
    tg = _targets(case)
    out = {}
    for name in ("numpy", "numba"):
        V.set_kernel_backend(name)
        out[name] = (
            V.horseshoe_velocity_tensor(case["P"], hs, tg),
            V.influence_matrix(case["P"], case["normals"], hs, case["n_unknowns"], tg),
            V.induced_velocity(case["Pv"], hs, case["gamma"], tg),
            V.velocity_tensor_unknowns(case["P"], hs, case["n_unknowns"], tg),
        )
    for ref, new in zip(out["numpy"], out["numba"]):
        assert np.max(np.abs(new - ref)) <= 1e-12 * np.max(np.abs(ref))


def _source_set(case: dict):
    """Rebuild the HorseshoeSet of a packed case (the public functions take it)."""
    a_k, b_k, kink, a_e, b_e, nxt, chain = case["kin"]
    return V.HorseshoeSet(
        a=case["a"], b=case["b"], a_te=case["a_te"], b_te=case["b_te"], wake_dir=case["d"],
        rc=np.sqrt(case["rc2"]), sign=case["sign"], column=case["column"], group=case["grp"],
        a_kink=a_k if kink else None, b_kink=b_k if kink else None,
        leg_next=(np.asarray(nxt, dtype=bool) if chain else None))


def _targets(case: dict):
    if not case["use_tg"]:
        return None
    return V.Targets(group=case["tg_group"], rc=np.sqrt(case["tg_rc2"]))


@pytest.mark.parametrize("parts", [0, 1, 2])
def test_core_matches_the_generic_core_on_random_horseshoes(parts):
    """The specialized core equals the generic core bit for bit, also with straight legs."""
    rng = np.random.default_rng(7)
    m, n = 6, 9
    P = np.ascontiguousarray(rng.normal(size=(m, 3)))
    a, b = (np.ascontiguousarray(rng.normal(size=(n, 3))) for _ in range(2))
    a_te = a + 0.3 * rng.normal(size=(n, 3))
    b_te = b + 0.3 * rng.normal(size=(n, 3))
    a_te[:3] = a[:3]  # some straight legs (zero-length chordwise segments)
    b_te[3:6] = b[3:6]
    d = np.ascontiguousarray(rng.normal(size=(n, 3)))
    d /= np.linalg.norm(d, axis=1)[:, None]
    rc2 = rng.uniform(1e-6, 1e-2, size=n)
    for i in range(m):
        for j in range(n):
            fast = nb._horseshoe_bent(P, i, a, b, a_te, b_te, d, j, rc2[j], parts)
            generic = nb._horseshoe_generic(P, i, a, b, a_te, b_te, d, j, rc2[j], parts,
                                            a_te, b_te, False, a_te, b_te)
            assert _same_bits(np.array(fast), np.array(generic[:3]))


def test_one_core_group_condition():
    """The core-group condition accepts one group only."""
    one = np.zeros(7, dtype=np.int64)
    two = np.array([0, 0, 1, 1, 0, 1, 0], dtype=np.int64)
    assert nb._one_core_group(one, one, False)
    assert nb._one_core_group(one, one, True)
    assert not nb._one_core_group(two, one, True)
    assert not nb._one_core_group(one, two, True)
    assert nb._one_core_group(two, two, False)
