"""Check sealed edges next to controls at zero deflection.

Geometry uses m, velocity uses m/s, and angles use rad.
"""

import warnings
from dataclasses import fields

import numpy as np
import pytest
from test_lattice_build_parity import (
    _assert_fingerprints,
    _fingerprint,
    _read_reference,
    _write_reference,
)

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import build_lattice


def _commuter(neighbour=True):
    controls = [vt.ControlSurface("aileron", 0.70, 0.95, 0.72, symmetric=False)]
    if neighbour:
        controls.insert(0, vt.ControlSurface("flap", 0.12, 0.68, 0.70))
    return vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=9.9, dihedral=np.radians(3), incidence=np.radians(2.5),
        sections=[vt.WingSection(e, 1.98, shape="4415") for e in (0, 1)],
        controls=controls,
    )])


def _light(neighbour=True):
    controls = [vt.ControlSurface("flap", 0, 0.55, 0.70)]
    if neighbour:
        controls.append(vt.ControlSurface("aileron", 0.6, 1, 0.75, symmetric=False))
    return vt.Aircraft(surfaces=[vt.LiftingSurface(
        name="wing", semi_span=5.5,
        sections=[vt.WingSection(
            y_frac=y / 5.5, chord=c, twist=np.radians(t), x_le=(1.63 - c) / 4,
            z_le=y * np.tan(np.radians(1.7)), shape="2412",
        ) for y, c, t in ((0, 1.63, 1.5), (2.6, 1.63, 1.5), (5.5, 1.13, -1.5))],
        controls=controls,
    )])


@pytest.fixture(autouse=True)
def _float64():
    old = gpu._precision
    gpu.set_precision("float64")
    lattice_cache.clear()
    yield
    lattice_cache.clear()
    gpu.set_precision(old)


def _solve(aircraft, condition, settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return vt.analyze(aircraft, condition, settings)


@pytest.mark.slow
@pytest.mark.parametrize("n_chord", [16, 25])
def test_aileron_derivative_with_neutral_flap(n_chord):
    """The rolling derivative [1/rad] agrees within five percent."""
    cond = vt.FlightCondition(V_inf=75, alpha=np.radians(2))
    settings = vt.SolverSettings(solver_type="vlm", n_chord=n_chord)
    values = []
    for neighbour in (True, False):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            values.append(vt.control_derivatives(
                _commuter(neighbour), cond, settings, controls=["aileron"], hinge_alpha=False,
            ).derivatives["aileron"].Cl)
    assert values[1] < 0
    assert values[0] < 0
    np.testing.assert_allclose(values[0], values[1], rtol=0.05, atol=0)


@pytest.mark.parametrize("n_chord", [8, 16, 24])
def test_light_flap_increment_with_neutral_aileron(n_chord):
    """The lift increment per rad agrees within five percent."""
    cond = vt.FlightCondition(V_inf=55, alpha=np.radians(4))
    settings = vt.SolverSettings(
        solver_type="vlm", n_panels=12, n_chord=n_chord, spacing="cosine", use_symmetry=False,
    )
    slopes = []
    for neighbour in (True, False):
        ac = _light(neighbour)
        base = _solve(ac, cond, settings).totals.CL
        ac.set_deflection("flap", np.radians(0.5))
        moved = _solve(ac, cond, settings).totals.CL
        slopes.append((moved - base) / np.radians(0.5))
    np.testing.assert_allclose(slopes[0], slopes[1], rtol=0.05, atol=0)


def _increment(case, n_chord, neighbour):
    """Return the control increment [1/rad] of a case on one chordwise mesh."""
    if case == "commuter":
        cond = vt.FlightCondition(V_inf=75, alpha=np.radians(2))
        settings = vt.SolverSettings(solver_type="vlm", n_chord=n_chord)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return vt.control_derivatives(
                _commuter(neighbour), cond, settings, controls=["aileron"], hinge_alpha=False,
            ).derivatives["aileron"].Cl
    cond = vt.FlightCondition(V_inf=55, alpha=np.radians(4))
    settings = vt.SolverSettings(
        solver_type="vlm", n_panels=12, n_chord=n_chord, spacing="cosine", use_symmetry=False,
    )
    ac = _light(neighbour)
    base = _solve(ac, cond, settings).totals.CL
    ac.set_deflection("flap", np.radians(0.5))
    moved = _solve(ac, cond, settings).totals.CL
    return (moved - base) / np.radians(0.5)


@pytest.mark.parametrize("case", ["light", pytest.param("commuter", marks=pytest.mark.slow)])
def test_control_increment_converges(case):
    """From 16 to 25 chordwise panels the increment changes as the case without the neighbour does.

    The case without the neighbour control has its own chordwise convergence
    (about 6 % for the commuter aileron), so the neighbour may not add more
    than one percentage point to the relative change.
    """
    change = {}
    for neighbour in (True, False):
        coarse, fine = _increment(case, 16, neighbour), _increment(case, 25, neighbour)
        change[neighbour] = abs(fine - coarse) / abs(coarse)
    assert abs(change[True] - change[False]) < 0.01, change


@pytest.mark.parametrize("kind", ["symmetric", "plain", "mirror"])
@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("neutral_symmetric", [True, False])
@pytest.mark.parametrize("neutral_inside", [True, False])
def test_strip_loads_and_totals_with_neutral_neighbour(
    kind, symmetric, neutral_symmetric, neutral_inside,
):
    """Seal each physical side and retain finite coefficients and strip loads."""
    active_span = (0.5, 1.0) if neutral_inside else (0.0, 0.5)
    neutral_span = (0.0, 0.5) if neutral_inside else (0.5, 1.0)
    wing = vt.LiftingSurface(
        name="wing", semi_span=4, dihedral=np.radians(3),
        is_symmetric=kind == "symmetric",
        sections=[vt.WingSection(e, 1, shape="2412") for e in (0, 1)],
        controls=[vt.ControlSurface("flap", *active_span, 0.7, np.radians(5), symmetric=symmetric)],
    )
    wing.controls.append(vt.ControlSurface("neutral", *neutral_span, 0.75, symmetric=neutral_symmetric))
    if kind == "mirror":
        wing = wing.mirrored()
    ac = vt.Aircraft(surfaces=[wing])
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=16, use_symmetry=False)
    cond = vt.FlightCondition(V_inf=30, alpha=np.radians(2))
    actual = _solve(ac, cond, settings)
    lat = actual.details["lattice"]
    assert not any("open slit" in note for note in lat.mesh_warnings)
    np.testing.assert_allclose(lat.te_right[:-1], lat.te_left[1:], rtol=0, atol=1e-14)
    for field in fields(actual.totals):
        if field.name == "trust":
            continue
        a = getattr(actual.totals, field.name)
        if a is not None:
            assert np.all(np.isfinite(a)), field.name
    for a_strip in actual.spanwise:
        for field in fields(a_strip):
            a = getattr(a_strip, field.name)
            if isinstance(a, np.ndarray):
                assert np.all(np.isfinite(a)), field.name


@pytest.mark.parametrize("kind", ["symmetric", "plain", "mirror"])
def test_neutral_join_control_gradients(kind):
    """Each control partial [1/rad] uses its own hinge at the sealed join."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4, dihedral=np.radians(3),
        is_symmetric=kind == "symmetric",
        sections=[vt.WingSection(e, 1) for e in (0, 1)],
        controls=[
            vt.ControlSurface("flap", 0, 0.5, 0.7),
            vt.ControlSurface("aileron", 0.5, 1, 0.75, symmetric=False),
        ],
    )
    if kind == "mirror":
        wing = wing.mirrored()
    settings = vt.SolverSettings(
        solver_type="vlm", n_panels=8, n_chord=4, use_symmetry=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        check = vt.check_gradients(
            vt.Aircraft(surfaces=[wing]),
            vt.FlightCondition(V_inf=30, alpha=np.radians(4), beta=np.radians(2)),
            settings, outputs=("CL", "CD", "Cl", "Cm", "Cn"),
            wrt=("controls",), n_directions=0, rtol=1e-6,
        )
    assert check["groups"]["controls"]["compared"] == 10
    assert check["pass"], check["details"]


def _preserved_case(both):
    ac = _light(both)
    ac.set_deflection("flap", np.radians(5))
    if both:
        ac.set_deflection("aileron", np.radians(2))
    settings = vt.SolverSettings(
        solver_type="vlm", n_panels=12, n_chord=16, spacing="cosine", use_symmetry=False,
    )
    return ac, settings


def _snapshot(both):
    """Record geometry [m], circulation [m^2/s], coefficients and strip loads."""
    ac, settings = _preserved_case(both)
    result = _solve(ac, vt.FlightCondition(V_inf=55, alpha=np.radians(4)), settings)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lat = build_lattice(ac, settings, n_chord=16)
    arrays = []
    for field in fields(lat):
        value = getattr(lat, field.name)
        if isinstance(value, np.ndarray):
            arrays.append(_fingerprint(f"lattice.{field.name}", value))
    arrays.append(_fingerprint("gamma", result.details["gamma"]))
    metadata = {}
    for field in fields(result.totals):
        if field.name != "trust":
            value = getattr(result.totals, field.name)
            if value is None:
                metadata[field.name] = None
            else:
                arrays.append(_fingerprint(f"totals.{field.name}", np.asarray(value)))
    for index, strip in enumerate(result.spanwise):
        for field in fields(strip):
            value = getattr(strip, field.name)
            if isinstance(value, np.ndarray):
                arrays.append(_fingerprint(f"spanwise.{index}.{field.name}", value))
    return dict(arrays=arrays, metadata=metadata), lat.mesh_warnings


def _assert_snapshot(actual, expected):
    assert actual["metadata"] == expected["metadata"]
    _assert_fingerprints(actual["arrays"], expected["arrays"])


def _regenerate():
    """Run this module directly to regenerate the sealed-control references."""
    old_device, old_precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    lattice_cache.clear()
    try:
        _write_reference("seal_edge_controls.json", {
            str(both): _snapshot(both)[0] for both in (False, True)
        })
    finally:
        lattice_cache.clear()
        gpu.set_precision(old_precision)
        gpu.set_device(old_device)


def test_two_deflected_controls_sealed():
    """Different hinges use a transition seal and match the reference."""
    snapshot, notes = _snapshot(True)
    assert not any("open slit" in note for note in notes)
    assert any("sealed by a transition strip" in note for note in notes)
    _assert_snapshot(snapshot, _read_reference("seal_edge_controls.json")["True"])


def test_single_control_preserved():
    """A deflected flap without a neighbour matches the reference."""
    snapshot, notes = _snapshot(False)
    assert not any("open slit" in note for note in notes)
    _assert_snapshot(snapshot, _read_reference("seal_edge_controls.json")["False"])


if __name__ == "__main__":
    _regenerate()
