"""Lattice references with exact metadata and round-off bounds for floats."""

import hashlib
import itertools
import json
import warnings
from dataclasses import fields, is_dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy.interpolate import BSpline, CubicSpline

from ventorum.core.datatypes import Aircraft, ControlSurface, LiftingSurface, SolverSettings, WingSection
from ventorum.geometry.lattice import build_lattice


def _aircraft(kind, deflected):
    """Return geometry in m and angles in rad, with analytic section polars."""
    if kind == "light":
        wing = LiftingSurface(
            name="wing", semi_span=5.5, position=np.array([0., 0., 1.2]),
            sections=[WingSection(y_frac=y / 5.5, chord=c, twist=np.radians(t),
                                  x_le=(1.63 - c) / 4, z_le=y * np.tan(np.radians(1.7)), shape="2412")
                      for y, c, t in [(0, 1.63, 1.5), (2.6, 1.63, 1.5), (5.5, 1.13, -1.5)]],
            controls=[ControlSurface(name="flap", eta_start=0, eta_end=.55, hinge_x_c=.70),
                      ControlSurface(name="aileron", eta_start=.6, eta_end=1, hinge_x_c=.75, symmetric=False)],
        )
        tc = 3.9 / 3.45
        tail = LiftingSurface(
            name="htail", semi_span=3.45 / 2, incidence=np.radians(-2),
            position=np.array([1.63 / 4 + 4.6 - tc / 4, 0., .1]),
            sections=[WingSection(y_frac=f, chord=tc, shape="0012") for f in [0, 1]],
            controls=[ControlSurface(name="elevator", eta_start=.10 / (3.45 / 2), eta_end=1, hinge_x_c=.60)],
        )
        fin = LiftingSurface(
            name="vtail", semi_span=1.5, is_symmetric=False, dihedral=np.pi / 2, sweep_le=np.radians(35),
            position=np.array([1.63 / 4 + 4.3 - 1.6 / 4, 0., .1]),
            sections=[WingSection(y_frac=f, chord=c, shape="0012") for f, c in [(0, 1.6), (1, 1.07)]],
            controls=[ControlSurface(name="rudder", eta_start=0, eta_end=1, hinge_x_c=.60)],
        )
        surfaces = [wing, tail, fin]
    else:
        wing = LiftingSurface(
            name="wing", semi_span=4., sweep_le=.23, dihedral=.08,
            sections=[WingSection(y_frac=0., chord=1.7, twist=.03, shape="2412"),
                      WingSection(y_frac=.45, chord=1.3, twist=.01, shape="4412"),
                      WingSection(y_frac=1., chord=.7, twist=-.04, shape="2412")],
        )
        surfaces = [wing]
        if kind == "swept":
            surfaces += [LiftingSurface(
                name="tail", semi_span=1.4, position=np.array([4., 0., .3]),
                sections=[WingSection(y_frac=f, chord=c) for f, c in [(0, .8), (1, .4)]],
            ), LiftingSurface(
                name="fin", semi_span=1.2, is_symmetric=False, dihedral=np.pi / 2, sweep_le=.3,
                position=np.array([3.8, 0., .3]),
                sections=[WingSection(y_frac=f, chord=c) for f, c in [(0, 1.), (1, .4)]],
            )]
        elif kind == "touching":
            wing.controls = [ControlSurface(name="inner", eta_start=0., eta_end=.5, hinge_x_c=.7),
                             ControlSurface(name="outer", eta_start=.5, eta_end=1., hinge_x_c=.7,
                                            symmetric=False)]
        else:
            wing.controls = [ControlSurface(name="flap", eta_start=.2, eta_end=.85, hinge_x_c=.713,
                                            symmetric=False)]
    if deflected:
        for si, surface in enumerate(surfaces):
            for ci, control in enumerate(surface.controls):
                control.deflection = np.radians((1 if ci == 0 else -1) * (9 - si))
    return Aircraft(surfaces=surfaces)


CASES = list(itertools.product(("light", "swept", "touching", "off_node"), (1, 4, 16),
                              ("uniform", "cosine"), (False, True)))


def _build(case):
    kind, n_chord, spacing, deflected = case
    settings = SolverSettings(n_panels=12 if kind == "light" else 5, spacing=spacing, use_symmetry=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lattice = build_lattice(_aircraft(kind, deflected), settings, n_chord=n_chord, chord_spacing=spacing)
    return lattice, [str(w.message) for w in caught]


def _arrays(value, path="lattice"):
    """Include nested arrays in surface slices, frames and geometry caches."""
    if isinstance(value, np.ndarray):
        yield path, value
    elif isinstance(value, CubicSpline):
        # Check the knots and polynomial coefficients. The spline also
        # holds references to modules, which can contain cycles.
        yield f"{path}.x", value.x
        yield f"{path}.c", value.c
    elif isinstance(value, BSpline):
        yield f"{path}.t", value.t
        yield f"{path}.c", value.c
    elif is_dataclass(value):
        for field in fields(value):
            yield from _arrays(getattr(value, field.name), f"{path}.{field.name}")
    elif isinstance(value, dict):
        for key in sorted(value, key=str):
            yield from _arrays(value[key], f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            yield from _arrays(item, f"{path}.{i}")
    elif hasattr(value, "__dict__"):
        yield from _arrays(vars(value), path)


def _fingerprint(path, array):
    """Record array structure, finite float moments and exact discrete bytes.

    Moments retain the units of the input array. Weights are dimensionless.
    Non-finite elements contribute zero to the moments and are counted exactly.
    """
    flat = array.ravel(order="C")
    finite = np.isfinite(flat)
    record = dict(path=path, shape=list(array.shape), dtype=array.dtype.str,
                  nonfinite=int(np.count_nonzero(~finite)))
    if np.issubdtype(array.dtype, np.floating):
        values = np.where(finite, flat, 0.0).astype(np.float64)
        record.update(
            sum=float(np.sum(values)),
            sum_abs=float(np.sum(np.abs(values))),
            weighted_sum=float(np.sum(values * np.linspace(1.0, 2.0, flat.size))),
        )
    else:
        record["sha256"] = hashlib.sha256(array.tobytes(order="C")).hexdigest()
    return record


def _assert_fingerprints(actual, expected, floors=None):
    """Compare exact structure and moments within 1e-10 * reference L1 + 1e-14.

    ``floors`` maps a path suffix to a larger absolute floor for arrays whose
    values are themselves round-off, such as solver residuals.
    """
    assert len(actual) == len(expected), "array count"
    for current, reference in zip(actual, expected):
        path = reference["path"]
        assert current.keys() == reference.keys(), path
        for key in ("path", "shape", "dtype", "nonfinite"):
            assert current[key] == reference[key], f"{path}: {key}"
        if "sha256" in reference:
            assert current["sha256"] == reference["sha256"], f"{path}: exact bytes"
        else:
            tolerance = 1e-10 * reference["sum_abs"] + 1e-14
            for suffix, floor in (floors or {}).items():
                if path.endswith(suffix):
                    tolerance = max(tolerance, floor)
            for key in ("sum", "sum_abs", "weighted_sum"):
                difference = abs(current[key] - reference[key])
                assert difference <= tolerance, (
                    f"{path}: {key}: difference {difference!r} exceeds {tolerance!r}"
                )


def _read_reference(filename):
    return json.loads((Path(__file__).with_name("data") / filename).read_text(encoding="utf-8"))


def _write_reference(filename, reference):
    """Write full-precision JSON without non-standard NaN or infinity values."""
    path = Path(__file__).with_name("data") / filename
    path.parent.mkdir(exist_ok=True)
    payload = json.dumps(reference, indent=2, allow_nan=False) + "\n"
    assert len(payload.encode("utf-8")) < 1_000_000, filename
    path.write_text(payload, encoding="utf-8")
    print(f"Wrote {filename}: {len(reference)} cases")


def _metadata_checksum(lattice, emitted):
    metadata = {key: getattr(lattice, key) for key in
                ("control_info", "join_warnings", "mesh_notes", "mesh_warnings") if hasattr(lattice, key)}
    metadata["emitted"] = emitted
    return hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()


def _regenerate():
    """Run this module directly to regenerate the lattice array references."""
    for kind in ("light", "swept", "touching", "off_node"):
        reference = {}
        for case in CASES:
            if case[0] == kind:
                lattice, emitted = _build(case)
                assert _metadata_checksum(lattice, emitted) == METADATA_REFERENCE[case]
                reference[json.dumps(case)] = [_fingerprint(p, a) for p, a in _arrays(lattice)]
        _write_reference(f"lattice_build_{kind}.json", reference)


# Keep the original control-data and warning-text hashes exact.
METADATA_REFERENCE = {
    ('light', 1, 'uniform', False): '479361b0049de0052e4ad4a09782e86f1c8ac4f96fa6c408305c3871d2f8cf55',
    ('light', 1, 'uniform', True): '6c0ade05ba5c8d6301b0de06056b8aaea80ad155b842113b362344603d3a50fb',
    ('light', 1, 'cosine', False): '8d5785cb34c2947965b618335026bf1ef654276af878f559b144956238fbaadb',
    ('light', 1, 'cosine', True): 'cd8235c1c753db521d51c47b2f78e314b22eb89e547caa99fc242c906876d8a4',
    ('light', 4, 'uniform', False): '01b00e61d128bc6e0018e5956671b11ae58491d9b367578eb523b67b1608e251',
    ('light', 4, 'uniform', True): '2192510f63b8df0f8ab3e86db00af8f2178451e93c7b05c35f39ca1175df8060',
    ('light', 4, 'cosine', False): '1366a3f4cd19bc0ef5448fbc0648f90aa3c7abb19275e253aca1d941945185b0',
    ('light', 4, 'cosine', True): 'b86a36301d02468cc74fa551791a8df5ea2934adb2db1092d90d9bb23a6df5cb',
    ('light', 16, 'uniform', False): 'dff08c04d90e9666fe0dea59da4b31c4d44fd2d028ed9db442b04656dc814b12',
    ('light', 16, 'uniform', True): 'b3215acb2dfac149377bb0ecd22f47d28781426db0373f93d1bb41e9fcc1a054',
    ('light', 16, 'cosine', False): 'ab58276e636ea2837fa2770e257196b396a8042ec916d68ed910ea1ac1f8991e',
    ('light', 16, 'cosine', True): '339f85cfcbc1c9411072602d539219cce2b453d7edf96ec031c8aa91d75e3e95',
    ('swept', 1, 'uniform', False): '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ('swept', 1, 'uniform', True): '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ('swept', 1, 'cosine', False): '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ('swept', 1, 'cosine', True): '33aa379391fab521b5d22dcc8b2a28ef974c3fb64139cade24b1509fdd13a5e7',
    ('swept', 4, 'uniform', False): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 4, 'uniform', True): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 4, 'cosine', False): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 4, 'cosine', True): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 16, 'uniform', False): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 16, 'uniform', True): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 16, 'cosine', False): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('swept', 16, 'cosine', True): '3c3a61975b2df25a99c0497eaf178c32ffd1e361b78e981fee8213536813fa8c',
    ('touching', 1, 'uniform', False): 'e6e3b2644304d95ff94f2c7bae92ad6471e6b5e0614e8f316147796762f445b8',
    ('touching', 1, 'uniform', True): '453143566ac1075162d161d4d5a397f703fa917701a9ae6fbdefb450dfe22468',
    ('touching', 1, 'cosine', False): '9c93b14f00fcea3f7d08bc0c1dc7b7e47436b8d4916fd300ab77be041a22abba',
    ('touching', 1, 'cosine', True): 'c537c9974148d80f1b2b51e6e96ffac03dd7a6bfb633c880b2c6894447ac1ff9',
    ('touching', 4, 'uniform', False): '8115a5faa4d6dad174ca8898bcdf8fca2a7338009a586e4d23bf7514fa6eb639',
    ('touching', 4, 'uniform', True): '55c2831a907d094e37451309940a62a270b509ce1bc9a08d2f713966f3c21a98',
    ('touching', 4, 'cosine', False): '4fe46961471f491a20b2893dbfd75d064517e0460fabf2eef7c6441c12ea5ad1',
    ('touching', 4, 'cosine', True): '3b6576a1ce327574d3c27ebf18d81c3ad8dda58ab4f743cada565f40b4ddc47b',
    ('touching', 16, 'uniform', False): 'b387650ee862377320778a5ad1c996efa5d36b58e4018c09dec5d35b61d3f392',
    ('touching', 16, 'uniform', True): '91b6051323213e4639c2696c64bd26540bd59180c1c37d623a304b7ecd0ce769',
    ('touching', 16, 'cosine', False): '339f01d7cc8158d99da7d09cb7bc33454ca3dda9c59a4cbbb75304763e51e102',
    ('touching', 16, 'cosine', True): '70303d4a64788607cfe1910072951717f14258a481ca4cfd61f3089e5b0131a4',
    ('off_node', 1, 'uniform', False): '8d85186580c73c33100e8a6f26a476caf735dfa9581e688699b30104e01aa39c',
    ('off_node', 1, 'uniform', True): 'c7941f99b7b73004e93a6dd4966b569831b85fb9df105bb996e41fb4b7bf7e44',
    ('off_node', 1, 'cosine', False): '8d85186580c73c33100e8a6f26a476caf735dfa9581e688699b30104e01aa39c',
    ('off_node', 1, 'cosine', True): 'c7941f99b7b73004e93a6dd4966b569831b85fb9df105bb996e41fb4b7bf7e44',
    ('off_node', 4, 'uniform', False): '6d33d29a6e36a9017621ab07e223282174745ff639ed816655ef9e5d145c3d80',
    ('off_node', 4, 'uniform', True): '4f7265410febdb18586841b2e6c825ab376b61ee277b683312a1d52ec9a8d8c6',
    ('off_node', 4, 'cosine', False): 'eb487c11fd4a2ec73635d30d3ee9616ee77b09f42333798a745f632bbe2b1d99',
    ('off_node', 4, 'cosine', True): 'fcaa76d9050c45004a59c717c8862fd26fc3c847903f91af422ada6c0063dd0c',
    ('off_node', 16, 'uniform', False): '5fe68d0266fb650b12ddb2de1551effdb2a2eaab921a5de2cb5592ce32a12622',
    ('off_node', 16, 'uniform', True): '12c67dcc538459ac1306739e74af647b9bf2013d541a5cd5d8d26f476dc2b61d',
    ('off_node', 16, 'cosine', False): '9661f38ff362266579045516ea54decb7a17598458cbf8d94d5542f9c0a9efe8',
    ('off_node', 16, 'cosine', True): '019c7daa9ec0a6ceed82750bebb05143272cfda913400f49116012eb9a430bad',
}


@pytest.mark.parametrize("case", CASES, ids=lambda c: "-".join(map(str, c)))
def test_lattice_build_exact_parity(case):
    lattice, emitted = _build(case)
    expected = _read_reference(f"lattice_build_{case[0]}.json")[json.dumps(case)]
    _assert_fingerprints([_fingerprint(p, a) for p, a in _arrays(lattice)], expected)
    assert _metadata_checksum(lattice, emitted) == METADATA_REFERENCE[case]


def test_fingerprint_accepts_roundoff():
    expected = np.array([1.0, -2.0, 3.0])
    actual = np.nextafter(expected, np.inf)
    _assert_fingerprints([_fingerprint("values", actual)], [_fingerprint("values", expected)])


@pytest.mark.parametrize("moment", ["sum", "sum_abs", "weighted_sum"])
def test_fingerprint_checks_each_moment(moment):
    expected = _fingerprint("values", np.array([1.0, -2.0, 3.0]))
    actual = dict(expected)
    actual[moment] += 1e-8 * expected["sum_abs"]
    with pytest.raises(AssertionError, match=moment):
        _assert_fingerprints([actual], [expected])


@pytest.mark.parametrize("change", ["path", "shape", "dtype", "nonfinite", "count"])
def test_fingerprint_metadata_is_exact(change):
    expected = _fingerprint("values", np.array([1.0, 2.0]))
    actual = dict(expected)
    if change == "count":
        fingerprints = []
    else:
        actual[change] = {"path": "other", "shape": [1, 2], "dtype": "<f4", "nonfinite": 1}[change]
        fingerprints = [actual]
    with pytest.raises(AssertionError):
        _assert_fingerprints(fingerprints, [expected])


@pytest.mark.parametrize("dtype", [np.int64, np.bool_])
def test_fingerprint_discrete_values_are_exact(dtype):
    expected = np.array([0, 1], dtype=dtype)
    actual = expected.copy()
    actual[0] = 1
    with pytest.raises(AssertionError):
        _assert_fingerprints([_fingerprint("values", actual)], [_fingerprint("values", expected)])


@pytest.mark.parametrize("values", [[], [np.nan, np.inf, -np.inf], [1.0, np.nan, -2.0]])
def test_fingerprint_nonfinite_and_empty_arrays(values):
    array = np.asarray(values, dtype=np.float64)
    fingerprint = _fingerprint("values", array)
    assert fingerprint["nonfinite"] == int(np.count_nonzero(~np.isfinite(array)))
    assert all(np.isfinite(fingerprint[key]) for key in ("sum", "sum_abs", "weighted_sum"))
    assert json.loads(json.dumps(fingerprint, allow_nan=False)) == fingerprint
    _assert_fingerprints([fingerprint], [fingerprint])


def test_fingerprint_rejects_relative_element_mutation():
    expected = np.array([1.0, -2.0, 3.0])
    actual = expected.copy()
    actual[2] *= 1 + 1e-8
    with pytest.raises(AssertionError):
        _assert_fingerprints([_fingerprint("values", actual)], [_fingerprint("values", expected)])


if __name__ == "__main__":
    _regenerate()
