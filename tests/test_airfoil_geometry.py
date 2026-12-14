"""Checks of the nose and mean line of an airfoil polygon."""

import numpy as np
import pytest

from ventorum.airfoil.geometry import AirfoilGeometryError, AirfoilShape


def _noisy_section() -> AirfoilShape:
    """Move both ordinates by 0.0013 chord near x/c = 0.0015 [-]."""
    shape = AirfoilShape.naca("0009", n_points=161)
    k = shape.leading_edge_index
    shape.coords[[k - 2, k + 2], 1] += 0.0013
    return shape


@pytest.mark.parametrize("code", ["0009", "2412", "4412", "23012"])
@pytest.mark.parametrize("n_points", [41, 81, 161, 321])
def test_smooth_nose_and_camber(code, n_points):
    """A round nose can have a large turn on a coarse mesh."""
    shape = AirfoilShape.naca(code, n_points=n_points)
    assert shape.problems() == []
    shape.validate()


def _check_surface_notes(shape):
    """Only the stored x axis can give a note on these smooth sections."""
    expected = [
        f"note: non-monotonic x on the {name} surface"
        for name, surface in (("upper", shape.upper()), ("lower", shape.lower()))
        if np.any(np.diff(surface[:, 0]) < -1e-12)
    ]
    assert shape.problems() == expected


@pytest.mark.parametrize("code", ["0006", "2206", "23006"])
@pytest.mark.parametrize("n_points", [41, 61])
def test_coarse_thin_nose(code, n_points):
    assert AirfoilShape.naca(code, n_points=n_points).problems() == []


def test_uniform_thin_nose():
    assert AirfoilShape.naca("0006", spacing="uniform", n_points=321).problems() == []


@pytest.mark.parametrize("code", ["23012", "4412", "4415", "2424", "4421", "6418"])
@pytest.mark.parametrize("n_points", [41, 81, 101, 161, 321])
def test_uniform_cambered_nose(code, n_points):
    _check_surface_notes(AirfoilShape.naca(code, spacing="uniform", n_points=n_points))


@pytest.mark.parametrize("code", ["0006", "0009", "2412", "2424", "4421", "6418"])
@pytest.mark.parametrize("panels", [40, 60, 80, 100, 160, 200, 300, 400])
def test_repanel_smooth_nose(code, panels):
    _check_surface_notes(AirfoilShape.naca(code).repanel(panels))


@pytest.mark.parametrize("code", ["0006", "0009", "2412", "2424", "4421", "6418"])
@pytest.mark.parametrize("per_side", [40, 80])
def test_cosine_smooth_nose(code, per_side):
    _check_surface_notes(AirfoilShape.naca(code).repanel_cosine(per_side))


@pytest.mark.parametrize("code", ["0006", "2412", "4415"])
@pytest.mark.parametrize("hinge", [0.6, 0.7, 0.8, 0.9])
@pytest.mark.parametrize("deflection", [-30, -10, 0, 10, 30, 45, 60])
def test_hinge_is_not_noise(code, hinge, deflection):
    _check_surface_notes(AirfoilShape.naca(code).with_flap(hinge, deflection))


def test_surface_order_uses_the_reference_nose_after_repaneling():
    """Both branches start at the nearest point even if the reference nose is off the grid."""
    shape = AirfoilShape.naca("0012", n_points=321).with_flap(0.75, 25.0)
    k = np.argmin(np.linalg.norm(shape.coords - shape.reference.leading_edge, axis=1))
    assert k != shape.leading_edge_index
    np.testing.assert_array_equal(shape.upper(), shape.coords[k::-1])
    np.testing.assert_array_equal(shape.lower(), shape.coords[k:])
    _check_surface_notes(shape)


def _rotate(shape, angle_deg):
    angle = np.deg2rad(angle_deg)
    c, s = np.cos(angle), np.sin(angle)
    return AirfoilShape(coords=shape.coords @ np.array([[c, s], [-s, c]]))


@pytest.mark.parametrize("angle_deg", [-5, 2, 5, 10])
def test_rotated_cambered_nose(angle_deg):
    _check_surface_notes(_rotate(AirfoilShape.naca("2412"), angle_deg))


@pytest.mark.parametrize("n_points", [61, 97, 201])
def test_smooth_mapped_section(n_points):
    from ventorum.reference.karman_trefftz import karman_trefftz_airfoil

    coords = karman_trefftz_airfoil((-0.07, 0.04), 10.0, n_points)
    _check_surface_notes(AirfoilShape(coords=coords))


def test_rotation_can_hide_a_reversal_in_the_input_axes():
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k - 2, 0] = 0.5 * shape.coords[k - 1, 0]
    rotated = _rotate(shape, -5)
    assert np.all(np.diff(rotated.upper()[:, 0]) > 0)
    assert any("leading-edge x reversal" in note for note in rotated.problems())


def test_flat_nose():
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k - 1:k + 2, 0] = 0.0
    assert any("leading-edge" in note for note in shape.problems())
    assert any("slope jump" in note for note in shape.problems())
    shape.validate()


def test_short_common_grid_has_no_mean_line_comparison():
    """A long first panel can leave too few stations for two differences."""
    shape = AirfoilShape.naca("0009", n_points=17)
    k = shape.leading_edge_index
    sparse = AirfoilShape(coords=np.vstack((shape.coords[:2], shape.coords[k:])))
    assert not any("mean-line" in note for note in sparse.problems())
    sparse.validate()


@pytest.mark.parametrize("angle_deg", [-5, 0, 5, 10])
def test_first_station_is_not_a_mean_line_peak(angle_deg):
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[[k - 1, k + 1], 1] += 0.001
    assert not any("mean-line" in note for note in _rotate(shape, angle_deg).problems())


@pytest.mark.parametrize("n_points", [81, 161, 321])
@pytest.mark.parametrize("angle_deg", [0, 5])
@pytest.mark.parametrize("both", [True, False])
def test_mean_line_bump_on_different_meshes(n_points, angle_deg, both):
    shape = AirfoilShape.naca("0012", n_points=n_points)
    k = shape.leading_edge_index
    j = np.argmin(abs(shape.upper()[:, 0] - 0.3))
    shape.coords[k - j, 1] += 0.002
    if both:
        shape.coords[k + j, 1] += 0.002
    notes = _rotate(shape, angle_deg).problems()
    assert any("mean-line oscillation" in note for note in notes)


def test_mean_line_bump_on_staggered_surfaces():
    shape = AirfoilShape.naca("2412")
    j = np.argmin(abs(shape.coords[:shape.leading_edge_index, 0] - 0.3))
    shape.coords[j, 1] += 0.002
    assert any("mean-line oscillation" in note for note in shape.problems())


def test_flap_does_not_hide_nose_damage():
    shape = AirfoilShape.naca("0009").with_flap(0.75, 15, hinge_treatment="none")
    shape.coords[shape.leading_edge_index - 2, 1] += 0.001
    assert any("leading-edge curvature" in note for note in shape.problems())


def test_small_nose_perturbation():
    """One displaced point can change curvature without reversing x."""
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k - 2, 1] += 0.001
    assert np.all(np.diff(shape.upper()[:, 0]) > 0)
    notes = shape.problems()
    assert any("leading-edge curvature" in note for note in notes)
    assert any("leading-edge slope jump" in note for note in notes)
    assert any("mean-line" in note for note in notes)
    shape.validate()


def test_slope_jump_without_curvature_reversal():
    shape = AirfoilShape.naca("0009")
    shape.coords[shape.leading_edge_index - 1, 1] += 0.001
    notes = shape.problems()
    assert any("leading-edge slope jump" in note for note in notes)
    assert not any("curvature" in note for note in notes)
    shape.validate()


def test_curvature_reversal_without_a_large_turn():
    shape = AirfoilShape.naca("0009")
    shape.coords[shape.leading_edge_index - 10, 1] += 0.001
    notes = shape.problems()
    assert any("leading-edge curvature" in note for note in notes)
    assert not any("slope jump" in note for note in notes)
    shape.validate()


def test_leading_edge_spacing():
    """Split a straight panel very close to one end."""
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index + 3
    extra = 0.95 * shape.coords[k] + 0.05 * shape.coords[k + 1]
    split = AirfoilShape(coords=np.insert(shape.coords, k + 1, extra, axis=0))
    notes = split.problems()
    assert any("leading-edge spacing" in note for note in notes)
    split.validate()


@pytest.mark.parametrize("side", [-1, 1])
def test_leading_edge_reversal(side):
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k + 2 * side, 0] = 0.5 * shape.coords[k + side, 0]
    notes = shape.problems()
    assert any("non-monotonic" in note for note in notes)
    assert any("leading-edge" in note and "reversal" in note for note in notes)
    assert sum("non-monotonic" in note or "reversal" in note for note in notes) == 1
    shape.validate()


def test_leading_edge_differs_from_minimum_x():
    """The farthest point can have a larger x than the nose in the file."""
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k - 1, 0] = 2e-6
    assert shape.leading_edge_index == k - 1
    assert np.argmin(shape.coords[:, 0]) == k
    assert any("minimum x" in note for note in shape.problems())
    assert sum("non-monotonic" in note or "minimum x" in note for note in shape.problems()) == 1
    shape.validate()


def test_reordered_nose_keeps_the_intersection_error():
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[[k - 1, k - 2]] = shape.coords[[k - 2, k - 1]]
    notes = shape.problems()
    assert any("leading-edge x reversal" in note for note in notes)
    with pytest.raises(AirfoilGeometryError, match="self-intersection"):
        shape.validate()


def test_noisy_mean_line_keeps_thickness_and_coordinates():
    clean = AirfoilShape.naca("0009")
    shape = _noisy_section()
    x = shape.upper()[:, 0]
    assert shape.camber(x[2]) == pytest.approx(0.0013)
    np.testing.assert_allclose(shape.thickness(x), clean.thickness(x), atol=1e-14, rtol=0)
    original = shape.coords.copy()
    for section in (shape, AirfoilShape(coords=shape.coords * 2.5 + [3.0, -1.0])):
        notes = section.problems()
        assert any("mean-line" in note for note in notes)
        assert all(note.startswith("note: ") for note in notes)
        section.validate()
    np.testing.assert_array_equal(shape.coords, original)


@pytest.mark.parametrize("sign", [-1, 1])
def test_mean_line_oscillation_scales_with_thickness(sign):
    """The same narrow peak or trough exceeds the limit only on the thin section."""
    for code, expected in (("0009", True), ("0018", False)):
        shape = AirfoilShape.naca(code)
        k = shape.leading_edge_index
        shape.coords[[k - 20, k + 20], 1] += sign * 0.001
        notes = shape.problems()
        assert any("mean-line" in note for note in notes) == expected
        assert not any("leading-edge" in note for note in notes)
        shape.validate()


def test_geometry_tool_returns_the_notes():
    from ventorum.agent import call_tool

    shape = _noisy_section()
    text = "Perturbed section\n" + "\n".join(f"{x} {y}" for x, y in shape.coords)
    result = call_tool("ventorum_airfoil_geometry", {"section": text})
    assert result["status"] == "success"
    assert any("mean-line" in note for note in result["problems"])
    assert result["problems"] == shape.problems()


def test_notes_do_not_hide_hard_defects():
    shape = _noisy_section()
    shape.coords[1] = shape.coords[0]
    with pytest.raises(AirfoilGeometryError, match="repeated consecutive points"):
        shape.validate()
    collapsed = AirfoilShape(coords=np.zeros((10, 2)))
    with pytest.raises(AirfoilGeometryError, match="repeated consecutive points"):
        collapsed.validate()


_KNOWN_LIMIT = "smooth section, coarse grid, known limit of the screen"
_FOUR_DIGIT = [
    "0006", "0009", "0012", "0015", "0018", "0021", "0024", "1408", "2408", "2412", "2415",
    "2418", "2424", "4412", "4415", "4421", "6409", "6412", "6418", "8412", "9512", "2206",
    "2812", "6306", "9906", "1301",
]
_FIVE_DIGIT = [
    "21012", "22012", "23012", "23015", "23018", "23021", "24012", "25012", "25018", "23006",
    "25006",
]
# Generator grids that still give a note. A strict xfail test below covers each one.
_GENERATOR_LIMITS = {("21012", 81, "uniform"), ("22012", 41, "uniform")}


def _extra_notes(shape):
    """Return the messages other than a plain surface-order note."""
    plain = ("note: non-monotonic x on the upper surface", "note: non-monotonic x on the lower surface")
    return [note for note in shape.problems() if note not in plain]


def test_generator_sections_have_no_extra_notes():
    """Smooth NACA sections from the generator give no new note on most grids."""
    found = []
    for code in _FOUR_DIGIT + _FIVE_DIGIT:
        for n_points in (41, 61, 81, 161, 321):
            for spacing in ("cosine", "uniform"):
                if (code, n_points, spacing) in _GENERATOR_LIMITS:
                    continue
                for closed_te in (False, True):
                    shape = AirfoilShape.naca(code, n_points=n_points, spacing=spacing, closed_te=closed_te)
                    notes = _extra_notes(shape)
                    if notes:
                        found.append((code, n_points, spacing, closed_te, notes))
    assert found == []


@pytest.mark.parametrize("code", ["0006", "2412", "4421", "9512", "23012"])
@pytest.mark.parametrize("n_points", [81, 161, 321])
def test_repanel_and_cosine_of_smooth_sections(code, n_points):
    """The package repaneling of a smooth section gives no new note at these counts."""
    shape = AirfoilShape.naca(code, n_points=n_points)
    for panels in (60, 80, 100, 160, 240, 400):
        assert _extra_notes(shape.repanel(panels)) == []
    for per_side in (40, 80):
        assert _extra_notes(shape.repanel_cosine(per_side)) == []


@pytest.mark.xfail(strict=True, reason=_KNOWN_LIMIT)
@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: AirfoilShape.naca("22012", n_points=41, spacing="uniform"), id="22012-41-uniform"),
        pytest.param(lambda: AirfoilShape.naca("21012", n_points=81, spacing="uniform"), id="21012-81-uniform"),
        pytest.param(lambda: AirfoilShape.naca("6306", n_points=161).repanel(40), id="6306-repanel-40"),
        pytest.param(lambda: AirfoilShape.naca("21012", n_points=81).repanel(40), id="21012-repanel-40"),
        pytest.param(lambda: AirfoilShape.naca("6306", n_points=41).repanel_cosine(40), id="6306-cosine-40"),
        pytest.param(lambda: AirfoilShape.naca("9906", n_points=41).repanel(100), id="9906-repanel-100"),
        pytest.param(lambda: AirfoilShape.naca("9906", n_points=41).repanel_cosine(40), id="9906-cosine-40"),
    ],
)
def test_smooth_coarse_sections_without_notes(build):
    """These smooth sections still give a note: about 20 panels per surface or uniform spacing."""
    assert _extra_notes(build()) == []


@pytest.mark.parametrize(("n_points", "per_side"), [(41, 40), (41, 80), (81, 80)])
def test_cosine_repanel_of_a_one_percent_section_has_uneven_nose_panels(n_points, per_side):
    """The nose panels of this output are uneven, so the spacing note is correct."""
    shape = AirfoilShape.naca("1301", n_points=n_points).repanel_cosine(per_side)
    assert any("irregular leading-edge spacing" in note for note in shape.problems())


def test_mean_line_note_gives_the_ratio_to_the_limit():
    """The note gives the ratio [-] of the departure to the larger limit."""
    notes = [note for note in _noisy_section().problems() if "mean-line" in note]
    assert len(notes) == 1
    ratio = float(notes[0].split(" is ")[1].split(" times")[0])
    assert ratio > 1.0
    assert "(0.5% of the maximum or 0.75% of the local thickness)" in notes[0]
