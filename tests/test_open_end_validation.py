"""Check the boundary solution of validation/open_end.py and the loads of bodies with an open end or a front face against it."""

import math

import numpy as np
import pytest

from validation import open_end
from ventorum.bodies import SlenderBody, lamb_factor
from ventorum.reference.analytic3d import prolate_spheroid_coefficients


def test_ring_velocity_is_the_integral_of_point_sources():
    x, r = np.array([0.3, -0.2]), np.array([0.7, 0.05])
    xi, rho = np.array([0.1, 0.4]), np.array([0.5, 0.6])
    angle = 2.0 * np.pi * (np.arange(400) + 0.5) / 400
    arm = np.stack((np.broadcast_to((x - xi)[:, None], (2, 400)), r[:, None] - rho[:, None] * np.cos(angle),
                    -rho[:, None] * np.sin(angle)))
    field = arm / np.linalg.norm(arm, axis=0) ** 3 / (4.0 * np.pi)
    axial, radial = open_end.ring_velocity(x, r, xi, rho)
    for k in range(2):
        weight = np.cos(k * angle) * rho[:, None] * 2.0 * np.pi / 400
        np.testing.assert_allclose(axial[k], np.sum(field[0] * weight, axis=1), rtol=1e-12)
        np.testing.assert_allclose(radial[k], np.sum(field[1] * weight, axis=1), rtol=1e-12)


@pytest.mark.parametrize("fineness", [3.0, 8.0])
def test_boundary_solution_of_a_spheroid(fineness):
    """The speeds and the moment have the closed form of Lamb. The error falls with the first power of the panel length."""
    axial, transverse, _ = prolate_spheroid_coefficients(fineness, 1.0)
    k1, k2 = axial / (2.0 - axial), transverse / (2.0 - transverse)
    errors, moments = [], []
    for n in (60, 120):
        angle = np.linspace(0.0, np.pi, n + 1)
        x, r = -fineness * np.cos(angle), np.append(np.sin(angle[:-1]), 0.0)
        speeds = open_end.skin_speeds(x, r)
        slope = np.array([np.diff(x), np.diff(r)]) / np.hypot(np.diff(x), np.diff(r))
        inner = np.abs(x[1:] + x[:-1]) < 1.8 * fineness
        errors.append([np.max(np.abs(speed - (1.0 + k) * part)[inner]) for speed, k, part in zip(speeds, (k1, k2), slope)])
        force, moment = open_end.end_loads(x, r, n)
        assert abs(force) < 1e-7
        moments.append(moment / (4.0 / 3.0 * np.pi * fineness))
    assert np.max(errors[0]) < 0.006 and np.all(np.array(errors[1]) < 0.7 * np.array(errors[0]))
    assert (moments[1] - k2 + k1) / (moments[0] - k2 + k1) == pytest.approx(0.5, abs=0.05)
    assert 2.0 * moments[1] - moments[0] == pytest.approx(k2 - k1, rel=5e-4)


def test_length_of_the_dead_water_has_no_effect():
    row = open_end.BODIES[2]
    short, long = (open_end.boundary_loads(row, 6, length) for length in (open_end.DEAD_WATER, 2.0 * open_end.DEAD_WATER))
    np.testing.assert_allclose(short, long, rtol=1e-3)


@pytest.mark.parametrize("front, nose", [(0.5, 1.5), (1.0, 1.0)])
def test_closed_body_with_a_front_face_has_no_lift(front, nose):
    """The face and the skin together have no force in potential flow. The isolated load has the same moment."""
    shape = ("ogive", front, nose, 3.5, 3.0, 0.0)

    def load(mesh):
        x, r = open_end.meridian(*shape, mesh)
        x, r = open_end.with_front_face(x, r, mesh)
        return open_end.end_loads(x, r, len(x) - 1)

    force, moment = 2.0 * load(20) - load(10)
    x, r = open_end.meridian(*shape, 20)
    code = open_end._slender(SlenderBody(x, 2.0 * r, 2.0 * r))
    assert abs(force) < 0.01 * 0.25 * np.pi and code[0] == 0.0
    assert code[1] == pytest.approx(moment + 0.5 * x[-1] * force, rel=0.08)


def test_front_face_gives_no_loss_of_lift():
    """Behind a front face and a cylinder, the lift has the slender limit of the end, for each size of the face.

    The moment is within 5 %. The flat end of a cylinder has the largest
    error: its lift is not at the face, but a part of the diameter behind it.
    """
    rows = [row for row in open_end.BODIES if row[1] > 0.0]
    assert [row[1] for row in rows] == [0.3, 0.6, 1.0]
    for row, record, limit in zip(rows, open_end.compare(tuple(rows), mesh=6)[1:], (0.05, 0.05, 0.12), strict=True):
        assert record["lift"] == pytest.approx(1.0, abs=0.02)
        # The momentum at the front face, as at an open end, would reduce the lift by the ratio of the areas.
        assert row[1] ** 2 > 4.0 * abs(record["lift"] - 1.0)
        assert record["code"] == pytest.approx(record["moment"], rel=limit)


def test_loads_of_bodies_with_an_open_end():
    """The lift is nearer to the slender limit than to k2 - k1 times this limit. The moment is within 10 %.

    Behind a cylinder, the lift is within 2 % of the slender limit. A conical
    tail ahead of the end gives more lift. A cone with its base as the end
    gives less lift, and it has the largest error of the moment.
    """
    closed, *every = open_end.compare(mesh=6)
    rows = [row for row in every if "front face" not in row["name"]]
    assert len(rows) == 9 and math.isnan(closed["lift"]) and closed["code"] == pytest.approx(closed["moment"], rel=2e-3)
    lift, code, moment = (np.array([row[key] for row in rows]) for key in ("lift", "code", "moment"))
    factor = np.array([lamb_factor(row["fineness"]) for row in rows])
    assert np.all(np.abs(lift - 1.0) < np.abs(lift - factor))
    tail = np.array(["conical" in row["name"] or "80 %" in row["name"] for row in rows])
    assert np.all(np.abs(lift[1:][~tail[1:]] - 1.0) < 0.02) and np.all((lift[tail] > 1.09) & (lift[tail] < 1.17))
    assert lift[0] == pytest.approx(0.85, abs=0.01)
    assert np.all(np.abs(code / moment - 1.0)[1:] < 0.1) and abs(code[0] / moment[0] - 1.0) < 0.2
    text = open_end.table([closed, *every])
    assert text.count("\n") == len(every) + 2 and "| closed spheroid | 8.0 | 0.915 | no lift |" in text
