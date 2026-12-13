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
    shape.validate()


def test_leading_edge_differs_from_minimum_x():
    """The farthest point can have a larger x than the nose in the file."""
    shape = AirfoilShape.naca("0009")
    k = shape.leading_edge_index
    shape.coords[k - 1, 0] = 2e-6
    assert shape.leading_edge_index == k - 1
    assert np.argmin(shape.coords[:, 0]) == k
    assert any("minimum x" in note for note in shape.problems())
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
