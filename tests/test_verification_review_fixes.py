# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Defects of the verification tools found by a review.

* The cambered-plate ground reference checked only the vortex and control
  points, so a plate whose trailing edge is below the ground was solved.
* The report comparator accepted a finite value replaced by an overflowed
  number (1e309 parses as infinity and inf <= inf is true).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from ventorum.reference.cambered_plate import cambered_plate

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "validation"))
import compare_reports  # noqa: E402


@pytest.mark.parametrize("explicit_mirror", [False, True])
def test_plate_crossing_the_ground_at_the_trailing_edge_is_refused(explicit_mirror):
    alpha = np.radians(5.0)
    h = 0.064  # quarter-chord height [m]; trailing edge at h - 0.75 sin(alpha) < 0
    assert h - 0.75 * np.sin(alpha) < 0.0
    with pytest.raises(ValueError, match="touches the ground"):
        cambered_plate(lambda x: 0.0 * x, lambda x: 0.0 * x, alpha=alpha, h=h, n_panels=4,
                       explicit_mirror=explicit_mirror)


def test_plate_clear_of_the_ground_still_solves():
    res = cambered_plate(lambda x: 0.0 * x, lambda x: 0.0 * x, alpha=np.radians(5.0), h=0.2, n_panels=4)
    assert np.isfinite(res["CL"]) and res["CL"] > 0.0


def test_comparator_refuses_an_overflowed_number():
    assert not compare_reports.numbers_equal(0.4212, float("1e309"))
    assert not compare_reports.lines_match("CL 0.4212", "CL 1e309")
    assert compare_reports.lines_match("CL 0.4212", "CL 0.4212")
