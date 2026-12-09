"""Check the sealed edge between two deflected controls.

Lengths use m, velocities use m/s, and deflections use rad. The finite
increments use a 0.5 deg step about flap 5 deg and aileron 2 deg.
"""

import hashlib
import warnings
from dataclasses import fields

import numpy as np
import pytest
from test_seal_edge_undeflected_control import _commuter, _light

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice_cache
from ventorum.geometry.lattice import build_lattice


@pytest.fixture(autouse=True)
def _float64():
    old = gpu._precision
    gpu.set_precision("float64")
    lattice_cache.clear()
    yield
    lattice_cache.clear()
    gpu.set_precision(old)


def _case(case, resolved=False):
    """Return the reproduction geometry [m] and its flight condition."""
    ac = (_commuter if case == "commuter" else _light)()
    ac.set_deflection("flap", np.radians(5))
    ac.set_deflection("aileron", np.radians(2))
    if resolved and case == "commuter":
        ac.surfaces[0].controls[0].eta_end = 0.65
    speed, alpha = (75, 2) if case == "commuter" else (55, 4)
    return ac, vt.FlightCondition(V_inf=speed, alpha=np.radians(alpha))


def _settings(case, n_span, n_chord, resolved=False):
    return vt.SolverSettings(
        solver_type="vlm", n_panels=n_span, n_chord=n_chord,
        spacing="uniform" if resolved else ("auto" if case == "commuter" else "cosine"),
        use_symmetry=False,
    )


def _measure(case, n_span, n_chord, resolved=False):
    """Return the base coefficient [-] and finite control increment [1/rad]."""
    ac, condition = _case(case, resolved)
    settings = _settings(case, n_span, n_chord, resolved)
    target, coefficient = ("aileron", "Cl") if case == "commuter" else ("flap", "CL")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = vt.analyze(ac, condition, settings)
        before = getattr(base.totals, coefficient)
        notes = list(base.details["lattice"].mesh_warnings)
        control = next(c for c in ac.surfaces[0].controls if c.name == target)
        ac.set_deflection(target, control.deflection + np.radians(0.5))
        after = getattr(vt.analyze(ac, condition, settings).totals, coefficient)
    if resolved:
        assert not any("open slit" in n or "closes on the mesh" in n for n in notes), notes
    lattice_cache.clear()
    return dict(
        case=case, n_span=n_span, n_chord=n_chord, resolved=resolved,
        base=float(before), per_rad=float((after - before) / np.radians(0.5)), notes=notes,
    )


@pytest.fixture(scope="module")
def refinement():
    """Measure each requested mesh once with CPU float64 arithmetic."""
    old_device, old_precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    try:
        yield {
            (case, ns, nc, resolved): _measure(case, ns, nc, resolved)
            for case in ("commuter", "light")
            for ns, nc, resolved in (
                (48, 8, False), (48, 16, False), (48, 25, False),
                (24, 16, False), (40, 8, True), (40, 16, True), (40, 25, True),
            )
        }
    finally:
        lattice_cache.clear()
        gpu.set_precision(old_precision)
        gpu.set_device(old_device)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["commuter", "light"])
@pytest.mark.parametrize("n_chord", [8, 16, 25])
def test_control_increment_matches_chordwise_reference(refinement, case, n_chord):
    """Compare at equal chord counts because the resolved gap also converges at first order."""
    actual = refinement[case, 48, n_chord, False]["per_rad"]
    reference = refinement[case, 40, n_chord, True]["per_rad"]
    np.testing.assert_allclose(actual, reference, rtol=0.05, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["commuter", "light"])
def test_control_increment_converges_spanwise(refinement, case):
    """The spanwise range is at most five percent of the finest result."""
    meshes = [(24, 16), (48, 16)]
    values = [refinement[case, ns, nc, False]["per_rad"] for ns, nc in meshes]
    assert np.ptp(values) <= 0.05 * abs(values[-1]), values


@pytest.mark.slow
@pytest.mark.parametrize("case", ["commuter", "light"])
@pytest.mark.parametrize("quantity", ["base", "per_rad"])
def test_resolved_gap_agreement(refinement, case, quantity):
    """The base and increment agree within ten percent with the resolved gap."""
    actual = refinement[case, 48, 25, False][quantity]
    reference = refinement[case, 40, 25, True][quantity]
    np.testing.assert_allclose(actual, reference, rtol=0.10, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["commuter", "light"])
def test_reference_coefficient_does_not_jump(refinement, case):
    """Refinement must not move the reference coefficient [-] out of bounds."""
    reference = refinement[case, 40, 25, True]["base"]
    actual = [
        refinement[case, ns, nc, False]["base"]
        for ns, nc in ((48, 8), (48, 16), (48, 25), (24, 16))
    ]
    np.testing.assert_allclose(actual, reference, rtol=0.10, atol=0)


@pytest.mark.parametrize("case", ["commuter", "light"])
@pytest.mark.parametrize("n_span", [12, 24, 48])
def test_edge_has_no_slit_note(case, n_span):
    """The reproduction lattices contain no open-slit note."""
    ac, _ = _case(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lat = build_lattice(ac, _settings(case, n_span, 16), n_chord=16)
    assert not any("open slit" in note for note in lat.mesh_warnings), lat.mesh_warnings


@pytest.mark.parametrize("case", ["commuter", "light"])
@pytest.mark.parametrize("n_span", [12, 24, 48])
def test_edge_nodes_coincide(case, n_span):
    """Each common trailing-edge node [m] has one position on both strips."""
    ac, _ = _case(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lat = build_lattice(ac, _settings(case, n_span, 16), n_chord=16)
    np.testing.assert_allclose(lat.te_right[:-1], lat.te_left[1:], rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", ["symmetric", "plain", "mirror"])
@pytest.mark.parametrize("n_chord", [4, pytest.param(16, marks=pytest.mark.slow)])
def test_both_deflected_control_gradients(kind, n_chord):
    """Both control partials [1/rad] agree with central finite differences."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4, dihedral=np.radians(3),
        is_symmetric=kind == "symmetric",
        sections=[vt.WingSection(e, 1) for e in (0, 1)],
        controls=[
            vt.ControlSurface("flap", 0, 0.5, 0.7, np.radians(5)),
            vt.ControlSurface("aileron", 0.5, 1, 0.75, np.radians(2), symmetric=False),
        ],
    )
    if kind == "mirror":
        wing = wing.mirrored()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=8, n_chord=n_chord, use_symmetry=False)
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


# Generated from the unchanged solver with CPU float64 and two threads.
_PRESERVED = {
    "resolved": (
        "1c435c7528e91dfaf01d65c29e26e7730fb3b954876f6d24473e6dbce568677e",
        [0.7390493376360641, 0.02459760525903566, -0.009731631775676644,
         -0.282878366090671, -2.477638287148481e-05],
    ),
    "neutral": (
        "c3247ac1a339812b859d763c19cb6c2c472404c805c361248e12783f476fa084",
        [0.7399997660373797, 0.02481079734364431, -1.8074128730579754e-17,
         -0.28406705253284475, -1.1683892928020627e-18],
    ),
    "single": (
        "fba59d96cb174576f9c392c142180786bdfb9b29ac3f5b4d733b71d66633b611",
        [0.7413686887506188, 0.024869522644695004, 3.1434704503989294e-17,
         -0.2844154816965931, -1.351675766487258e-18],
    ),
}


@pytest.mark.parametrize("variant", ["resolved", "neutral", "single"])
def test_other_control_cases_preserved(variant):
    """Keep geometry in bits and integrated coefficients [-] to round-off."""
    ac, condition = _case("light")
    settings = _settings("light", 12, 16)
    if variant == "resolved":
        settings = _settings("light", 40, 16, True)
    elif variant == "neutral":
        ac.set_deflection("aileron", 0.0)
    else:
        ac.surfaces[0].controls.pop()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = vt.analyze(ac, condition, settings)
    lat = result.details["lattice"]
    assert not any("open slit" in note for note in lat.mesh_warnings)
    if variant == "resolved":
        assert not any("closes on the mesh" in note for note in lat.mesh_warnings)
    digest = hashlib.sha256()
    for field in fields(lat):
        value = getattr(lat, field.name)
        if isinstance(value, np.ndarray):
            digest.update(field.name.encode())
            digest.update(value.tobytes())
    geometry, expected = _PRESERVED[variant]
    assert digest.hexdigest() == geometry
    actual = [float(getattr(result.totals, key)) for key in ("CL", "CDi", "Cl", "Cm", "Cn")]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
