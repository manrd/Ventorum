"""Check the sealed edge between two deflected controls.

Lengths use m, velocities use m/s, and deflections use rad. The finite
increments use a 0.5 deg step about flap 5 deg and aileron 2 deg.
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
from test_seal_edge_undeflected_control import _commuter, _light

import ventorum as vt
from ventorum import gpu
from ventorum.geometry import lattice_cache
from ventorum.geometry.controls import ControlJoinField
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
    """Compare equal chord counts because the resolved base coefficient [-] also changes."""
    meshes = ((48, 8), (48, 16), (48, 25), (24, 16))
    reference = [refinement[case, 40, nc, True]["base"] for _, nc in meshes]
    actual = [
        refinement[case, ns, nc, False]["base"]
        for ns, nc in meshes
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
@pytest.mark.parametrize("gap", [False, True])
def test_both_deflected_control_gradients(kind, n_chord, gap):
    """Both control partials [1/rad] agree with central finite differences."""
    wing = vt.LiftingSurface(
        name="wing", semi_span=4, dihedral=np.radians(3),
        is_symmetric=kind == "symmetric",
        sections=[vt.WingSection(e, 1) for e in (0, 1)],
        controls=[
            vt.ControlSurface("flap", 0, 0.5, 0.7, np.radians(5)),
            vt.ControlSurface("aileron", 0.625 if gap else 0.5, 1, 0.75,
                              np.radians(2), symmetric=False),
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


@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("angles", [(5, 2), (5, -2), (-2, 5), (5, 0), (0, 2), (0, 0)])
def test_edge_hinge_is_fixed(gap, angles):
    """Touching nodes blend the hinges; a gap keeps each side hinge [-]."""
    left = vt.ControlSurface("left", 0, 0.4, 0.7, np.radians(angles[0]))
    right = vt.ControlSurface("right", 0.6 if gap else 0.4, 1, 0.8,
                              np.radians(angles[1]))
    field = ControlJoinField([left, right], "plain", lambda _: 1, lambda _: 1)
    eta = np.array([0, 0.4, 0.6, 1]) if gap else np.array([0, 0.4, 1])
    controls = [left, None, right] if gap else [left, right]
    hinges = [0.7, 0.8, 0.8] if gap else [0.7, 0.8]
    terms = [field.at(e)[0] for e in eta]
    spans = {id(c): (c.eta_start, c.eta_end) for c in (left, right)}
    edge, _ = field._seal_deflected_edges(eta, controls, hinges, terms, spans)
    expected = [0.7, 0.8] if gap else [0.75, 0.75]
    actual = edge[1] if gap else [edge[0, 1], edge[1, 0]]
    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0)


def _continuity_rows(case, n_span, flap_deflected):
    """Measure changes through zero in rad, m and dimensionless coefficients."""
    aircraft, condition = _case(case)
    aircraft.set_deflection("aileron", 0.0)
    if not flap_deflected:
        aircraft.set_deflection("flap", 0.0)
    settings = _settings(case, n_span, 16)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = vt.analyze(aircraft, condition, settings)
        lat = base.details["lattice"]
        for step in (1e-7, 1e-9, 1e-11):
            values = []
            changes = []
            for sign in (-1, 1):
                perturbed = aircraft.clone()
                perturbed.set_deflection("aileron", sign * step)
                result = vt.analyze(perturbed, condition, settings)
                new = result.details["lattice"]
                values.append(result.totals.CL)
                changes.append([
                    abs(result.totals.CL - base.totals.CL),
                    max(float(np.max(np.abs(getattr(new, name) - getattr(lat, name))))
                        for name in ("a", "b", "te_left", "te_right")),
                    float(np.max(np.abs(new.cp - lat.cp))),
                    float(np.max(np.abs(new.normal_bc - lat.normal_bc))),
                ])
            rows.append(dict(
                step=step, changes=np.max(changes, axis=0).tolist(),
                left=(base.totals.CL - values[0]) / step,
                right=(values[1] - base.totals.CL) / step,
                central=(values[1] - values[0]) / (2 * step),
            ))
    lattice_cache.clear()
    return rows


@pytest.mark.slow
@pytest.mark.parametrize("case", ["commuter", "light"])
@pytest.mark.parametrize("n_span", [12, 24])
@pytest.mark.parametrize("flap_deflected", [False, True])
def test_edge_geometry_is_smooth_through_zero(case, n_span, flap_deflected):
    """Positions [m], normals [-] and CL [-] have no jump at zero rad."""
    rows = _continuity_rows(case, n_span, flap_deflected)
    for coarse, fine in zip(rows, rows[1:]):
        # The step decreases by 100. Allow coefficient round-off at zero slope.
        assert np.all(np.asarray(fine["changes"]) <= 0.02 * np.asarray(coarse["changes"]) + 1e-14), rows
    assert np.all(np.asarray(rows[-1]["changes"]) < 1e-8), rows
    for row in rows:
        # CL is even in the aileron angle, so its slope at zero is near zero.
        # Division by the step magnifies the CL round-off of about 1e-13.
        atol = max(1e-6, 1e-13 / row["step"])
        np.testing.assert_allclose([row["left"], row["right"]], row["central"], rtol=1e-4, atol=atol)


@pytest.mark.parametrize("case", ["commuter", "light"])
@pytest.mark.parametrize("n_span", [12, 24])
def test_edge_rotation_geometry_is_independent_of_deflection(case, n_span):
    """Hinge fractions [-] and axis endpoints stay fixed through zero rad."""
    aircraft, _ = _case(case)
    baseline = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for flap, aileron in ((5, 2), (5, 0), (0, 2), (0, 0), (5, -2)):
            aircraft.set_deflection("flap", np.radians(flap))
            aircraft.set_deflection("aileron", np.radians(aileron))
            lat = build_lattice(aircraft, _settings(case, n_span, 16), n_chord=16)
            field = lat.geom_cache["flap_field"]
            actual = {key: field[key] for key in ("hinge", "edge_hinge", "far_hinge", "far", "partner")}
            if baseline is None:
                baseline = actual
            for key, value in actual.items():
                np.testing.assert_array_equal(value, baseline[key], err_msg=key)


def _neutral_aileron_case(beta_deg):
    """Return the neutral-aileron geometry [m] and condition [rad, m/s]."""
    foil = vt.LinearAirfoil(
        name="section", a0=2 * np.pi, alpha_L0=np.radians(-2),
        Cd0=0.008, Cm0=-0.05,
    )
    wing = vt.LiftingSurface(
        name="wing", semi_span=5,
        sections=[vt.WingSection(0, 2, airfoil=foil), vt.WingSection(1, 1, airfoil=foil)],
        controls=[
            vt.ControlSurface("flap", 0.2, 0.55, 0.75, np.radians(3)),
            vt.ControlSurface("aileron", 0.6, 0.95, 0.7, 0.0, symmetric=False),
        ],
    )
    aircraft = vt.Aircraft(surfaces=[wing])
    condition = vt.FlightCondition(V_inf=30, alpha=np.radians(4), beta=np.radians(beta_deg))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=2)
    return aircraft, condition, settings


@pytest.mark.parametrize("beta_deg,axes", [(0, "body"), (2, "stability")])
def test_neutral_aileron_next_to_deflected_flap_gradients(beta_deg, axes):
    """Both control partials [1/rad] follow the seal across zero aileron."""
    aircraft, condition, settings = _neutral_aileron_case(beta_deg)
    outputs = ("CL", "CY", "Cl", "Cn")
    step = 1e-7  # rad
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        gradient = vt.gradients(aircraft, condition, settings, outputs=outputs,
                                wrt=("controls",), axes=axes)
        for control in aircraft.surfaces[0].controls:
            values = []
            for sign in (-1, 1):
                perturbed = aircraft.clone()
                perturbed.set_deflection(control.name, control.deflection + sign * step)
                result = vt.analyze(perturbed, condition, settings)
                moments = result.moments(axes)
                values.append([result.totals.CL, result.totals.CY, moments["Cl"], moments["Cn"]])
            central = (np.asarray(values[1]) - values[0]) / (2 * step)
            actual = [gradient.jacobian[output]["controls"][control.name] for output in outputs]
            # Division by the small step magnifies coefficient round-off.
            scale = np.max(np.abs(values))
            atol = max(1e-9, 1e-15 * scale / step)
            np.testing.assert_allclose(actual, central, rtol=1e-6, atol=atol,
                                       err_msg=control.name)


@pytest.mark.parametrize("case", ["mdo", "commuter", "light"])
def test_neutral_aileron_seal_is_continuous(case):
    """CL [-] and node positions [m] approach the neutral seal from both sides."""
    if case == "mdo":
        aircraft, condition, settings = _neutral_aileron_case(2)
    else:
        aircraft, condition = _case(case)
        aircraft.set_deflection("aileron", 0.0)
        settings = _settings(case, 24, 16)
    step = 1e-9  # rad
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        base = vt.analyze(aircraft, condition, settings)
        moved = []
        for sign in (-1, 1):
            perturbed = aircraft.clone()
            perturbed.set_deflection("aileron", sign * step)
            result = vt.analyze(perturbed, condition, settings)
            moved.append(result.totals.CL)
            np.testing.assert_allclose(result.totals.CL, base.totals.CL,
                                       rtol=1e-8, atol=0)
            for name in ("a", "b", "te_left", "te_right"):
                expected = getattr(base.details["lattice"], name)
                actual = getattr(result.details["lattice"], name)
                assert np.max(np.abs(actual - expected)) <= 1e-8 * np.max(np.abs(expected)), name
    left = (base.totals.CL - moved[0]) / step
    right = (moved[1] - base.totals.CL) / step
    central = (moved[1] - moved[0]) / (2 * step)
    # Division by the small step magnifies the CL round-off of about 1e-13 [1/rad].
    np.testing.assert_allclose([left, right], central, rtol=1e-4, atol=max(1e-6, 1e-13 / step))


def test_two_gap_strips_share_the_hinge_of_the_join():
    """The cubic moves the common edge of the gap strips into the aileron join."""
    ac, _ = _case("light")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lat = build_lattice(ac, _settings("light", 40, 16, True), n_chord=16)
    field = lat.geom_cache["flap_field"]
    for j in (17, 63):
        assert field["hinge"][j - 1] != field["hinge"][j]
        assert field["angle"][j, 0] != 0.0
        assert field["edge_hinge"][j - 1, 1] == field["edge_hinge"][j, 0] == 0.75
        np.testing.assert_allclose(lat.te_right[j - 1], lat.te_left[j], rtol=0, atol=1e-14)


# Use the local hinge of each edge and turn the normal at the control point.
# The drag uses one Trefftz core per wake node.
_PRESERVED = {
    "resolved": [0.7391977561444562, 0.024605210479420946, -0.009732793631275948,
                 -0.28265544248807495, -2.453922253331014e-05],
    # The neutral edge between different hinges uses the fixed mean hinge.
    "neutral": [0.7345661095396809, 0.02453008645203983, 2.188331416384971e-17,
                -0.28113146696502317, 6.5687293928026e-19],
    "single": [0.7347041722167201, 0.024528772538872014, -1.1980886429564627e-17,
               -0.28115707599495565, 1.153019011419986e-18],
}


def _preserved_result(variant):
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
    return result


@pytest.mark.parametrize("variant", ["resolved", "neutral", "single"])
def test_other_control_cases_preserved(variant):
    """Match geometry references and integrated coefficients [-] to round-off."""
    result = _preserved_result(variant)
    lat = result.details["lattice"]
    assert not any("open slit" in note for note in lat.mesh_warnings)
    if variant == "resolved":
        assert not any("closes on the mesh" in note for note in lat.mesh_warnings)
    arrays = [_fingerprint(field.name, getattr(lat, field.name)) for field in fields(lat)
              if isinstance(getattr(lat, field.name), np.ndarray)]
    _assert_fingerprints(arrays, _read_reference("open_slit_controls.json")[variant])
    expected = _PRESERVED[variant]
    actual = [float(getattr(result.totals, key)) for key in ("CL", "CDi", "Cl", "Cm", "Cn")]
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)


def _regenerate():
    """Run this module directly to regenerate the preserved geometry references."""
    old_device, old_precision = gpu.get_device(), gpu._precision
    gpu.set_device("cpu")
    gpu.set_precision("float64")
    lattice_cache.clear()
    try:
        reference = {}
        for variant in _PRESERVED:
            lat = _preserved_result(variant).details["lattice"]
            reference[variant] = [
                _fingerprint(field.name, getattr(lat, field.name)) for field in fields(lat)
                if isinstance(getattr(lat, field.name), np.ndarray)
            ]
        _write_reference("open_slit_controls.json", reference)
    finally:
        lattice_cache.clear()
        gpu.set_precision(old_precision)
        gpu.set_device(old_device)


if __name__ == "__main__":
    _regenerate()
