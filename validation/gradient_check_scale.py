# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure the scale and the limits of the two backward-error checks of the gradients.

Run from the repository root::

    python -m validation.gradient_check_scale
    python -m validation.gradient_check_scale --checks inviscid --configs gpu-float32
    python -m validation.gradient_check_scale --write

The inviscid gradients and the V1 gradients check that the production state
solves the lattice system of their reference copy (see "Limits of the
backward-error checks" in ``docs/theory/gradients.md``). In ground effect a
matrix entry is the sum of the influence of the lattice (the wing part) and of
its ground image (the image part). The scale of the checks is the sum of the
magnitudes of the two parts. The scale of a row also has a floor relative to
the largest row scale of the system.

Correct states
--------------
For each state the script gives the plain backward error, with the scale
``|A| |g| + f`` of each row, and the value of the check. The groups are:

* ``random``: random wings from a fixed seed (sweep -20 to 60 deg, taper,
  dihedral, twist, sideslip, mesh, both control-point rules), in free air and
  at h/c 0.02 to 1. The script leaves out a wing that touches the ground.
* ``ground``: h/c 0.01 to 0.03 with coarse and with fine meshes.
* ``surfaces``: a wing with a tail, and two wings 10 mm and 1 mm apart.
* ``unloaded``: a wing with symmetric sections at zero lift, beside a small fin
  with load. The scale of the rows of the wing can then be more than 1e7 times
  smaller than that of the rows of the fin. The elimination with partial
  pivoting is stable for the system, not for each row, and the float32 error of
  the influence of a far vortex is not relative to this influence.
* ``lines``: lifting lines with up to 500 strips.
* ``offset``: the worst case of the float64 round-off. The reference copy and
  the production solve stretch the coordinates at a Mach number, each in its
  own way. The round-off of the stretched coordinates is relative to the
  distance from the origin, and it is large relative to the size of very small
  panels. The states have a winglet with a tip chord of 5 mm or 20 mm, 25 m or
  100 m from the origin.
* ``sweep``: the worst case of the float32 round-off, for a sweep of 60 to
  80 deg and 8 to 32 chordwise rows (float32 production solve only). The last
  control point of the root strip has the same x as the end of the chordwise
  leg at the inner side of this strip. It is then at the distance
  ``c / (4 n_c tan(sweep))`` from this end. The float32 vector from the end of
  the leg has an error that is relative to the length of the leg.

Defective copies
----------------
The script changes the reference copy on purpose. Some defects have one size:
the sign of one matrix entry, vortex cores with a radius of zero, and a ground
image that is missing or wrong. The others are a relative change of one matrix
entry, of the vortex cores, of the influence of the wing on itself, of the
strength of the ground image or of the height. For these the script finds the
largest change that passes: it scales the change until the backward error is
just below the level of the check. A float32 state has two levels, the
round-off floor (above it the result has a note) and the limit.

The error of a copy is the difference between its gradient and the gradient of
the correct copy of the same production state, relative to the largest
derivative of each output. The script also gives the difference between the
float32 gradient and the float64 gradient of the correct copy.

The script stops with an error when a correct state is above a limit of the
code, or when the gradient of a copy that passes has an error above the value
of ``LARGEST_ERROR``. The values hold for the states of the script. They are
not a bound for all states: the effect of a small defect on a gradient depends
on the state.

``--write`` puts the tables into ``docs/_gradient_check_scale.inc``. It needs
an NVIDIA GPU. ``--json FILE`` keeps the measured values, and ``--records FILE``
makes the tables from such a file again without a measurement. Do not type the
numbers into a document by hand. The float32 values depend on the GPU: they
change in the leading digits with another GPU or driver. All angles of the
cases are in deg.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import sys
import time
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import torch

import ventorum as vt
from validation.v1_backward_error import (
    CONFIGS as V1_CONFIGS,
    REPO_ROOT,
    _limit,
    _names,
    _number,
    flight,
    lattice,
    polar,
    surface,
)
from ventorum import gpu
from ventorum.core.datatypes import Aircraft, FlightCondition, SolverSettings
from ventorum.core.errors import GroundStrikeError
from ventorum.sensitivity import adjoint, viscous

#: The include file of the theory manual that ``--write`` makes.
INCLUDE = REPO_ROOT / "docs" / "_gradient_check_scale.inc"

#: Production configurations: name -> (device setting, precision setting, precision of the production solve).
#: ``cpu-float32`` is a float64 production solve with float32 gradients.
CONFIGS = {
    "cpu-float64": ("cpu", "float64", "float64"),
    "cpu-float32": ("cpu", "float32", "float64"),
    "gpu-float64": ("gpu", "float64", "float64"),
    "gpu-float32": ("gpu", "float32", "float32"),
}

#: The checks and their configurations. The V1 gradient always runs in float64, so it has no ``cpu-float32``.
CHECKS = {"inviscid": tuple(CONFIGS), "V1": tuple(V1_CONFIGS)}

#: Configurations of the defective copies: one float64 and one float32 production solve. The float64 gradients
#: come first, because they are the reference of the float32 gradients.
DEFECT_CONFIGS = ("cpu-float64", "gpu-float32")

#: Largest gradient error [-] of a copy that passes, for each precision of the production solve and each level of the
#: check. The script stops with an error when it finds a larger one.
LARGEST_ERROR = {("float32", "note"): 0.03, ("float32", "limit"): 0.15, ("float64", "limit"): 2e-5}

#: Number of random wings and their seed.
RANDOM_WINGS = 200
SEED = 1

#: Groups of the correct states and their text in the table.
GROUPS = {
    "random": "Random wings, sweep -20 to 60 deg, free air and h/c 0.02 to 1",
    "ground": "Wings at h/c 0.01 to 0.03",
    "surfaces": "Wing and tail, and two wings 10 mm and 1 mm apart",
    "unloaded": "Wing at zero lift beside a small fin with load, free air and h/c 0.3",
    "lines": "Lifting lines with up to 500 strips, free air and h/c 1.5",
    "offset": "Winglet with a tip chord of 5 or 20 mm, 25 or 100 m from the origin, Mach 0.3",
    "sweep": "Worst case of a high sweep: 60 to 80 deg, 8 to 32 chordwise rows",
}

#: Groups with the worst case of the round-off: the text on the limits also gives the value without them.
WORST_CASES = ("offset", "sweep")

#: Outputs of the gradients that the script compares.
OUTPUTS = ("CL", "CD", "Cm")


@dataclasses.dataclass(frozen=True)
class State:
    """One flight state: its group, its text, the geometry, the condition and the settings."""

    group: str
    label: str
    geometry: Any
    condition: FlightCondition
    settings: SolverSettings


@dataclasses.dataclass
class Record:
    """The measured values of one state, or of one defective copy of a state."""

    check: str
    config: str
    group: str
    label: str
    plain: float
    """Backward error with the scale ``|A| |g| + f`` of each row [-]."""
    omega: float
    """Value of the check [-]: with the scale of the two parts and the floor of the row scale."""
    lower: float = float("nan")
    """Value of the check with a tenth of the floor of the row scale [-]."""
    defect: str | None = None
    size: float | None = None
    """Relative change of the defect [-], or None for a defect with one size only."""
    level: str | None = None
    """Level of the check that the change is just below: "note" or "limit"."""
    errors: dict[str, float] = dataclasses.field(default_factory=dict)
    """Error of the gradient of each output [-]."""

    @property
    def precision(self) -> str:
        """Return the precision of the production solve."""
        return CONFIGS[self.config][2]

    @property
    def error(self) -> float:
        """Return the largest error of the gradient [-], or a value that is not a number when one of them is not."""
        return float(np.max(list(self.errors.values())))

    @property
    def where(self) -> str:
        """Return the text of the output with the largest error, of the defect (if any) and of the state."""
        output = [max(self.errors, key=self.errors.__getitem__)] if self.errors else []
        defect = [] if self.defect is None else [self.defect[0].lower() + self.defect[1:]]
        return ", ".join([*output, *defect, *([] if self.size is None else [_change(self.size)]), self.label])


# --------------------------------------------------------------------------- states
def _air(h: float | None) -> str:
    """Return the text of a height in root chords (None: free air)."""
    return "free air" if h is None else f"h/c {h:g}"


def random_states(count: int = RANDOM_WINGS, seed: int = SEED) -> list[State]:
    """Return *count* random wings with a root chord of 1 m. Some of them touch the ground."""
    rng = np.random.default_rng(seed)
    states = []
    for _ in range(count):
        sweep = float(rng.choice([-20.0, 0.0, 10.0, 25.0, 35.0, 45.0, 60.0]))
        n_panels, n_chord = int(rng.choice([6, 10, 16, 24, 40])), int(rng.choice([1, 2, 4, 6, 8, 12]))
        n_chord = min(n_chord, 320 // n_panels)
        h = (None, None, 0.02, 0.03, 0.05, 0.1, 0.3, 1.0)[int(rng.integers(8))]
        low = h is not None and h < 0.2
        alpha = round(float(rng.uniform(0.1, 1.0) if low else rng.uniform(-2.0, 7.0)), 2)
        beta = float(rng.choice([0.0, 0.0, 2.0, 8.0]))
        twist = 0.0 if low else float(rng.choice([0.0, 0.0, 1.0, 3.0]))
        fixed = bool(rng.integers(2)) and n_chord > 1
        settings = lattice(n_panels, n_chord, fixed)
        settings.spacing = str(rng.choice(["auto", "cosine", "uniform"]))
        semi_span, tip = round(float(rng.uniform(1.0, 8.0)), 2), float(rng.choice([1.0, 0.7, 0.4, 0.2]))
        dihedral = float(rng.choice([0.0, 0.0, 3.0, 6.0]))
        states.append(State(
            "random", f"sweep {sweep:g} deg, taper ratio {tip:g}, {_air(h)}, {alpha:g} deg, sideslip {beta:g} deg, "
            f"{n_panels} x {n_chord} panels",
            surface(semi_span=semi_span, tip=tip, sweep_deg=sweep, dihedral_deg=dihedral, twist_deg=twist),
            flight(alpha, h, beta), settings))
    return states


def ground_states() -> list[State]:
    """Return wings at h/c 0.01 to 0.03 with coarse and with fine meshes."""
    return [
        State("ground", f"{_air(h)}, taper ratio {tip:g}, {alpha:g} deg, {n} x {nc} panels",
              surface(semi_span=3.5, tip=tip), flight(alpha, h), lattice(n, nc, fixed))
        for h, alpha in ((0.01, 0.2), (0.01, 0.4), (0.02, 0.2), (0.02, 1.0), (0.03, 1.0)) for tip in (1.0, 0.7)
        for n, nc, fixed in ((6, 2, True), (10, 4, False), (10, 8, True), (24, 8, False))
    ]


def sweep_states() -> list[State]:
    """Return wings with a high sweep whose last root control point is beside the end of a chordwise leg.

    The spacing is a cosine. The end strips then have the width
    ``b sin^2(pi / (2 n))`` for the semi-span b and n strips, and their control
    points are at one quarter of this width. The semi-span gives the
    control point the x of the end of the leg. Small changes of the semi-span
    give other rounding errors.
    """
    states = []
    for sweep in (60.0, 70.0, 75.0, 80.0):
        for nc in (8, 16, 32):
            for n in (10, 20):
                width = 1.0 / (nc * np.tan(np.radians(sweep)))
                for factor in (0.99, 1.0, 1.001, 1.03):
                    semi_span = float(factor * width / np.sin(0.5 * np.pi / n) ** 2)
                    if 0.4 <= semi_span <= 12.0:
                        settings = lattice(n, nc)
                        settings.spacing = "cosine"
                        states.append(State("sweep", f"sweep {sweep:g} deg, semi-span {semi_span:.3g} chords, "
                                            f"{n} x {nc} panels",
                                            surface(semi_span=semi_span, tip=1.0, sweep_deg=sweep), flight(5.0), settings))
    return states


def wing_and_tail() -> Aircraft:
    """Return a tapered wing with a tail 0.3 m above its plane."""
    tail = surface("Tail", semi_span=1.2, root=0.5, tip=0.35, position=(3.5, 0.0, 0.3), n_panels=5)
    return Aircraft(name="Plane", surfaces=[surface(), tail])


def surface_states() -> list[State]:
    """Return a wing with a tail, and two wings with a vertical gap of 10 mm and of 1 mm."""
    states = [State("surfaces", f"wing and tail, {_air(h)}", wing_and_tail(), flight(alpha, h), lattice(12, 4))
              for h, alpha in ((None, 5.0), (0.3, 2.0), (0.05, 0.5))]
    for gap in (0.01, 0.001):
        pair = [surface(name, semi_span=3.5, tip=0.4, sweep_deg=25.0, position=(0.0, 0.0, z))
                for name, z in (("Lower", 0.0), ("Upper", gap))]
        states += [State("surfaces", f"two wings {1e3 * gap:g} mm apart, {n} x {nc} panels",
                         Aircraft(name="Pair", surfaces=pair), flight(4.0), lattice(n, nc))
                   for n, nc in ((7, 4), (16, 8))]
    return states


def unloaded_states() -> list[State]:
    """Return unswept wings at zero lift beside a small fin with load.

    The fin is in the plane of symmetry and has 10 strips. Its load comes from
    a sideslip or from an incidence of its sections. The sections of the wing
    are symmetric, so the wing has only the small circulation that the fin
    induces. The round-off of the elimination sets which of these states have
    a large plain backward error, so there are many of them.
    """
    states = []
    for semi_span, tip in ((8.0, 1.0), (10.0, 0.5), (15.0, 0.5)):
        for height, x in ((0.4, 10.0), (0.5, 8.0), (1.2, 5.0)):
            for beta, incidence in ((5.0, 0.0), (0.0, 4.0)):
                load = f"sideslip {beta:g} deg" if beta else f"fin incidence {incidence:g} deg"
                aircraft = wing_and_fin(semi_span, tip, height, x, incidence)
                for settings, h in ((lattice(20, 4), None), (lattice(40, 1, False), None), (lattice(30, 2, False), None),
                                    (lattice(20, 4), 0.3), (SolverSettings(solver_type="linear", n_panels=20), None),
                                    (SolverSettings(solver_type="linear", n_panels=40), None)):
                    line = settings.solver_type == "linear"
                    mesh = f"{settings.n_panels} strips" if line else f"{settings.n_panels} x {settings.n_chord} panels"
                    states.append(State("unloaded", f"wing {2.0 * semi_span:g} m, taper ratio {tip:g}, fin {height:g} m at "
                                        f"{x:g} m, {load}, {_air(h)}, {mesh}", aircraft, flight(0.0, h, beta), settings))
    return states


def wing_and_fin(semi_span: float, tip: float, height: float, x: float, incidence_deg: float = 0.0) -> Aircraft:
    """Return a flat wing with a root chord of 1 m and a fin of the given height [m] and a chord of 0.5 m at *x* [m]."""
    fin = surface("Fin", semi_span=height, root=0.5, tip=0.5, dihedral_deg=90.0, position=(x, 0.0, 0.0),
                  is_symmetric=False, n_panels=10)
    for section in fin.sections:
        section.twist = float(np.radians(incidence_deg))
    return Aircraft(name="WingFin", surfaces=[surface(semi_span=semi_span, tip=tip), fin])


def line_states() -> list[State]:
    """Return linear and nonlinear lifting lines, in free air and at h/c 1.5."""
    return [
        State("lines", f"{solver} lifting line, {n} strips, {_air(h)}", surface(sweep_deg=15.0), flight(4.0, h, beta),
              SolverSettings(solver_type=solver, n_panels=n, tolerance=1e-12))
        for solver in ("linear", "nonlinear") for n in (20, 100, 500) for h, beta in ((None, 3.0), (1.5, 0.0))
        if solver == "linear" or n < 500
    ]


def offset_states() -> list[State]:
    """Return a wing with a small winglet far from the origin of the coordinates, at Mach 0.3 in free air."""
    states = []
    for x in (25.0, 100.0):
        for tip in (0.02, 0.005):
            winglet = surface("Winglet", semi_span=0.9, root=0.2, tip=tip, sweep_deg=60.0, dihedral_deg=60.0,
                              position=(x + 0.4, 3.0, 0.0), is_symmetric=False)
            aircraft = Aircraft(name="Winglet", surfaces=[surface(tip=0.2, position=(x, 0.0, 0.0)), winglet])
            for n, nc in ((12, 10), (40, 6)):
                for spacing in ("uniform", "cosine"):
                    settings = lattice(n, nc, False)
                    settings.chord_spacing = spacing
                    states.append(State("offset", f"winglet with a tip chord of {1e3 * tip:g} mm, {x:g} m from the origin, "
                                        f"{n} x {nc} panels, {spacing} rows", aircraft, flight(4.0, None, 5.0, mach=0.3),
                                        settings))
    return states


def correct_states(count: int = RANDOM_WINGS) -> list[State]:
    """Return all states of the first part."""
    return [*random_states(count), *ground_states(), *surface_states(), *unloaded_states(), *line_states(),
            *offset_states(), *sweep_states()]


def defect_states() -> list[State]:
    """Return the states whose reference copies the script changes.

    The rectangular wings very near the ground are among those with the
    largest effect of a small defect on the gradient, in a search with 260
    wings at h/c 0.005 to 0.3 (aspect ratios 2 to 12, five meshes).
    """
    swept = {"semi_span": 4.0, "tip": 0.5, "sweep_deg": 25.0, "dihedral_deg": 3.0}
    wing = {"semi_span": 3.5, "tip": 0.7}
    line = SolverSettings(solver_type="linear", n_panels=20)
    cases = [
        ("rectangular wing", surface(semi_span=4.0, tip=1.0), flight(5.0), lattice(12, 4)),
        ("swept wing", surface(**swept), flight(5.0, None, 3.0), lattice(16, 4, False)),
        ("sweep 60 deg", surface(semi_span=3.0, tip=0.4, sweep_deg=60.0), flight(6.0), lattice(20, 8)),
        ("wing and tail", wing_and_tail(), flight(5.0), lattice(12, 2)),
        ("lifting line", surface(sweep_deg=15.0), flight(5.0), line),
        ("lifting line", surface(), flight(5.0, 1.5), line),
        ("swept wing", surface(**swept), flight(4.0, 1.0), lattice(16, 4)),
        ("wing and tail", wing_and_tail(), flight(2.0, 0.3), lattice(12, 4)),
        ("tapered wing", surface(**wing), flight(2.0, 0.1), lattice(16, 6)),
        ("tapered wing", surface(**wing), flight(1.0, 0.05), lattice(16, 8)),
        ("swept wing", surface(semi_span=3.0, tip=0.6, sweep_deg=20.0), flight(0.5, 0.03, 2.0), lattice(12, 6)),
        ("tapered wing", surface(**wing), flight(1.0, 0.02), lattice(24, 8, False)),
        ("tapered wing", surface(**wing), flight(1.0, 0.02), lattice(10, 4, False)),
        *((f"rectangular wing of aspect ratio {2.0 * semi_span:g}", surface(semi_span=semi_span, tip=1.0),
           flight(alpha, h), lattice(n, nc, False))
          for semi_span, alpha, h, n, nc in ((1.0, 2.5, 0.05, 40, 8), (3.5, 1.0, 0.02, 24, 8), (3.5, 1.0, 0.02, 40, 8),
                                             (1.0, 1.0, 0.02, 24, 8), (3.5, 0.4, 0.01, 10, 4), (6.0, 0.1, 0.005, 10, 4))),
        ("wing at zero lift with a small fin", wing_and_fin(10.0, 0.5, 0.4, 10.0), flight(0.0, None, 5.0), lattice(20, 4)),
        ("wing at zero lift with a small fin", wing_and_fin(10.0, 0.5, 0.4, 10.0), flight(0.0, None, 5.0), line),
        ("wing at zero lift with a small fin", wing_and_fin(8.0, 1.0, 1.2, 5.0), flight(0.0, 0.3, 5.0), lattice(20, 4)),
    ]
    states = []
    for name, geometry, condition, settings in cases:
        angles = f"{np.degrees(condition.alpha):.3g} deg"
        if condition.beta:
            angles += f", sideslip {np.degrees(condition.beta):.3g} deg"
        mesh = (f"{settings.n_panels} strips" if settings.solver_type == "linear"
                else f"{settings.n_panels} x {settings.n_chord} panels")
        group = "unloaded" if "zero lift" in name else "defects"
        states.append(State(group, f"{name}, {_air(condition.h)}, {angles}, {mesh}", geometry, condition, settings))
    return states


def inputs(state: State) -> tuple[str, ...]:
    """Return the inputs of the gradient of a state whose reference copy the script changes."""
    names = ("alpha", "beta", "V_inf") if state.group == "unloaded" else ("alpha", "V_inf")
    return names if state.condition.h is None else (*names, "h")


# --------------------------------------------------------------------------- defects
@contextlib.contextmanager
def _replaced(owner: Any, name: str, function: Any) -> Iterator[None]:
    """Replace an attribute and restore it at the end."""
    real = getattr(owner, name)
    setattr(owner, name, function)
    try:
        yield
    finally:
        setattr(owner, name, real)


def _entry(kind: str, factor: float) -> contextlib.AbstractContextManager:
    """Multiply one entry of the middle row of each reference matrix: the largest one or the median one."""
    real = adjoint.TorchReference.forward

    def forward(self: Any, t: dict, g: Any, *, system_only: bool = False) -> tuple:
        outputs, matrix, rhs = real(self, t, g, system_only=system_only)
        row = matrix.shape[0] // 2
        order = torch.argsort(matrix[row].detach().abs())
        column = order[-1 if kind == "large" else order.numel() // 2]
        change = torch.zeros_like(matrix)
        change[row, column] = (factor - 1.0) * matrix[row, column].detach()
        return outputs, matrix + change, rhs

    return _replaced(adjoint.TorchReference, "forward", forward)


def _height(factor: float) -> contextlib.AbstractContextManager:
    """Multiply the height of each reference copy."""
    real = adjoint.TorchReference.forward

    def forward(self: Any, t: dict, g: Any, *, system_only: bool = False) -> tuple:
        if t.get("h") is not None:
            t = {**t, "h": t["h"] * factor}
        return real(self, t, g, system_only=system_only)

    return _replaced(adjoint.TorchReference, "forward", forward)


def _vortices(change: Callable[[dict], None]) -> contextlib.AbstractContextManager:
    """Change the vortices of each reference matrix: *change* edits their cores and their signs."""
    real = adjoint.TorchReference._normal_matrix

    def matrix(self: Any, P: Any, N: Any, a: Any, bv: Any, a_te: Any, b_te: Any, wd: Any, rc2: Any, group: Any,
               sign: Any, col: Any, n_u: int, target_group: Any, target_rc: Any, **options: Any) -> Any:
        data = {"rc2": rc2, "sign": sign, "target_rc": target_rc}
        change(data)
        return real(self, P, N, a, bv, a_te, b_te, wd, data["rc2"], group, data["sign"], col, n_u,
                    target_group, data["target_rc"], **options)

    return _replaced(adjoint.TorchReference, "_normal_matrix", matrix)


def _image_strength(factor: float) -> Callable[[dict], None]:
    """Return a change that multiplies the circulation of the ground images."""
    def change(data: dict) -> None:
        data["sign"] = torch.where(data["sign"] < 0.0, factor * data["sign"], data["sign"])
    return change


def _one_image_missing(data: dict) -> None:
    """Remove the ground image of one panel."""
    images = torch.nonzero(data["sign"] < 0.0).reshape(-1)
    if images.numel():
        data["sign"] = data["sign"].index_fill(0, images[images.numel() // 2], 0.0)


def _core(factor: float) -> Callable[[dict], None]:
    """Return a change that multiplies the core radii."""
    def change(data: dict) -> None:
        data["rc2"] = factor**2 * data["rc2"]
        if data["target_rc"] is not None:
            data["target_rc"] = factor * data["target_rc"]
    return change


def _own_influence(factor: float) -> contextlib.AbstractContextManager:
    """Multiply the influence of the first surface on itself in each reference matrix."""
    real = adjoint.TorchReference.forward

    def forward(self: Any, t: dict, g: Any, *, system_only: bool = False) -> tuple:
        outputs, matrix, rhs = real(self, t, g, system_only=system_only)
        group = self.b["tgt_group_unknown"]
        first = (group == group[0]).to(matrix.dtype)
        return outputs, matrix * (1.0 + (factor - 1.0) * torch.outer(first, first)), rhs

    return _replaced(adjoint.TorchReference, "forward", forward)


@dataclasses.dataclass(frozen=True)
class Defect:
    """One kind of defect of the reference copy."""

    name: str
    change: Callable[[float], contextlib.AbstractContextManager]
    """Function that makes the defect with the given relative change [-]."""
    start: float | None = None
    """First relative change of the search [-], or None for a defect with one size only."""


def defects(state: State) -> list[Defect]:
    """Return all defects of the reference copy of *state*.

    A state in ground effect also has the defects of the ground image and of
    the height, and a state with more than one surface has the defect of the
    influence of the first surface on itself.
    """
    pair = len(getattr(state.geometry, "surfaces", ())) > 1
    ground = state.condition.h is not None
    return [
        Defect("One large entry of the matrix", lambda s: _entry("large", 1.0 + s), 1e-4),
        Defect("One median entry of the matrix", lambda s: _entry("median", 1.0 + s), 1e-2),
        Defect("Sign of one large entry", lambda s: _entry("large", -1.0)),
        Defect("Sign of one median entry", lambda s: _entry("median", -1.0)),
        Defect("Radius of the vortex cores", lambda s: _vortices(_core(1.0 + s)), 1e-3),
        Defect("Vortex cores with a radius of zero", lambda s: _vortices(_core(0.0))),
        *([Defect("Influence of the wing on itself", lambda s: _own_influence(1.0 + s), 1e-5)] if pair else []),
        *([Defect("No ground image", lambda s: _vortices(_image_strength(0.0))),
           Defect("Wrong sign of the ground image", lambda s: _vortices(_image_strength(-1.0))),
           Defect("Ground image of one panel missing", lambda s: _vortices(_one_image_missing)),
           Defect("Strength of the ground image", lambda s: _vortices(_image_strength(1.0 + s)), 1e-6),
           Defect("Height", lambda s: _height(1.0 + s), 1e-6)] if ground else []),
    ]


def defect_names() -> list[Defect]:
    """Return one defect of each kind, in the order of the table."""
    return defects(State("defects", "", wing_and_tail(), flight(1.0, 0.3), lattice(4, 1)))


# --------------------------------------------------------------------------- measurement
@contextlib.contextmanager
def production(config: str) -> Iterator[None]:
    """Select the device and the precision, without warnings; restore the settings at the end."""
    name, precision, _ = CONFIGS[config]
    old = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(name)
        gpu.set_precision(precision)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])


def _with_floors(value: Callable[[float], float]) -> tuple[float, float, float]:
    """Return the values ``plain``, ``omega`` and ``lower`` of :class:`Record` [-].

    *value* gives the backward error of one state. Its argument is the level
    above which it assembles the two parts of the matrix: infinity gives the
    scale ``|A|``, and a negative level the scale of the parts.
    """
    floor = adjoint._ROW_SCALE_FLOOR
    with _replaced(adjoint, "_ROW_SCALE_FLOOR", 0.0):
        plain = value(float("inf"))
    with _replaced(adjoint, "_ROW_SCALE_FLOOR", 0.1 * floor):
        lower = value(-1.0)
    return plain, value(-1.0), lower


class InviscidCase:
    """The production state of an inviscid gradient and its reference copy."""

    def __init__(self, state: State, wrt: tuple[str, ...]) -> None:
        self.wrt = wrt
        self.prep = adjoint._prepare_case(state.geometry, state.condition, state.settings, "body", wrt, OUTPUTS)
        self.precision = self.prep["precision_primal"]
        self.device = self.prep["device"]

    def values(self) -> tuple[float, float, float]:
        """Return the values ``plain``, ``omega`` and ``lower`` of :class:`Record` [-]."""
        matrix, rhs, g, terms = adjoint.float64_check_system(self.prep, with_terms=True)
        return _with_floors(lambda level: adjoint._state_backward_error(self.prep, matrix, rhs, g, terms, level))

    def measure(self) -> tuple[tuple[float, float, float], dict]:
        """Return the values of :meth:`values` and the gradient. The checks refuse nothing."""
        with _replaced(adjoint, "_forward_check", lambda *args: 0.0):
            _, jacobian, _, _ = adjoint._adjoint_solve(self.prep, self.wrt, lambda out: [(k, out[k]) for k in OUTPUTS])
        return self.values(), jacobian


class ViscousCase:
    """The production state of a V1 gradient and its reference copy."""

    def __init__(self, state: State, wrt: tuple[str, ...]) -> None:
        self.wrt = wrt
        # The wings of the group "unloaded" have symmetric sections: also their polar.
        section = polar(5.1, 0.0 if state.group == "unloaded" else -1.5, stall_deg=30.0, end_deg=45.0)
        self.prep, self.state = viscous._prepare_viscous(
            state.geometry, state.condition, state.settings, section, "body", wrt, OUTPUTS, "auto",
            "one_variable", 50, 1e-10, 1.0)
        self.precision = self.prep["precision_primal"]
        self.device = self.prep["device"]

    def measure(self, outputs: tuple[str, ...] = OUTPUTS) -> tuple[tuple[float, float, float], dict]:
        """Return the values of :meth:`values` and the gradient. The checks refuse nothing."""
        real = viscous._coupling_backward_errors
        seen: list[tuple[float, float, float]] = []

        def record(*args: Any) -> tuple[float, float]:
            # The last argument is the level below which the parts are not necessary.
            seen.append(_with_floors(lambda level: float(np.max(real(*args[:-1], level)))))
            return 0.0, 0.0

        with (_replaced(viscous, "_coupling_backward_errors", record),
              _replaced(viscous, "_forward_difference", lambda *args: 0.0)):
            jacobian, _ = viscous._viscous_pass(self.prep, self.state, self.wrt, outputs)
        return seen[-1], jacobian

    def values(self) -> tuple[float, float, float]:
        """Return the values ``plain``, ``omega`` and ``lower`` of :class:`Record` [-]."""
        return self.measure(("CL",))[0]


def make_case(check: str, state: State, config: str, wrt: tuple[str, ...] = ("alpha",)) -> Any:
    """Return the prepared case of *check*; it must run in the configuration *config*."""
    case = {"inviscid": InviscidCase, "V1": ViscousCase}[check](state, wrt)
    expected = "cuda" if CONFIGS[config][0] == "gpu" else "cpu", CONFIGS[config][2]
    if (case.device, case.precision) != expected:
        raise RuntimeError(f"{state.label}: the production solve ran in {case.precision} on {case.device}, "
                           f"not in {config}.")
    return case


def used(check: str, config: str, state: State) -> bool:
    """Return True when *check* uses *state* in *config*.

    The V1 coupling has no nonlinear lifting line. The worst case of the
    float32 round-off needs a float32 production solve.
    """
    if state.group == "sweep" and CONFIGS[config][2] != "float32":
        return False
    return check == "inviscid" or state.settings.solver_type != "nonlinear"


def measure_correct(checks: Sequence[str], configs: Sequence[str], count: int = RANDOM_WINGS) -> list[Record]:
    """Return one record for each correct state, check and configuration."""
    records = []
    for check in checks:
        for config in (c for c in CHECKS[check] if c in configs):
            start, found = time.perf_counter(), []
            with production(config):
                for state in correct_states(count):
                    if not used(check, config, state):
                        continue
                    try:
                        values = make_case(check, state, config).values()
                    except GroundStrikeError:
                        continue
                    found.append(Record(check, config, state.group, state.label, *values))
            records += found
            print(f"{check} {config}: {len(found)} correct states, largest plain value "
                  f"{max(r.plain for r in found):.1e}, largest value of the check {max(r.omega for r in found):.1e} "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)
    return records


def gradient_errors(jacobian: dict, reference: dict, wrt: tuple[str, ...]) -> dict[str, float]:
    """Return the largest difference of two gradients for each output, relative to its largest derivative [-]."""
    errors = {}
    for name in OUTPUTS:
        exact = np.array([float(reference[name][key]) for key in wrt])
        change = np.array([float(jacobian[name][key]) for key in wrt]) - exact
        errors[name] = float(np.max(np.abs(change)) / np.max(np.abs(exact)))
    return errors


def levels(precision: str) -> dict[str, float]:
    """Return the levels of the check for a production solve in *precision*: name -> backward error [-]."""
    note = {"note": adjoint._RESIDUAL_FLOOR_FLOAT32} if precision == "float32" else {}
    return {**note, "limit": limit(precision)}


def largest_change(case: Any, defect: Defect, bound: float, start: float, correct: float) -> tuple[float, tuple, dict]:
    """Return the largest change of *defect* that passes *bound*, with the values and the gradient of this copy.

    The backward error is proportional to a small change, so each step
    scales the change to 90 percent of *bound*. The round-off of the correct
    copy hides a very small change: the step then has the factor 30. Between a
    change that passes and one that does not, a step out of this range takes
    the geometric mean. The search stops at a value of 70 to 100 percent of
    *bound*, or when a change of 1 passes.

    Parameters
    ----------
    case : InviscidCase or ViscousCase
        Prepared case.
    defect : Defect
        Defect with a relative change.
    bound : float
        Level of the check [-].
    start : float
        First relative change [-].
    correct : float
        Backward error of the correct copy [-].
    """
    size, best, above = start, None, float("inf")
    for _ in range(12):
        with defect.change(size):
            values, jacobian = case.measure()
        omega = values[1]
        if omega > bound:
            above = min(above, size)
        elif best is None or size > best[0]:
            best = size, values, jacobian
        if best is not None and (best[1][1] >= 0.7 * bound or best[0] >= 1.0 or above <= 1.1 * best[0]):
            break
        size *= 30.0 if omega <= min(bound, 3.0 * correct) else 0.9 * bound / omega
        if best is not None and not best[0] < size < above:
            size = float(np.sqrt(best[0] * above)) if np.isfinite(above) else 2.0 * best[0]
        size = min(size, 1.0)
    if best is None:
        raise RuntimeError(f"{defect.name}: no change passes the level {bound:g}.")
    return best


def measure_defects(checks: Sequence[str], configs: Sequence[str]) -> list[Record]:
    """Return the records of the reference copies of :func:`defect_states`, for each check and configuration.

    The first record of a state is the correct copy. Its error is the
    difference between the float32 gradient and the float64 gradient.
    """
    records = []
    exact: dict[tuple[str, str], dict] = {}
    for check in checks:
        for config in (c for c in DEFECT_CONFIGS if c in configs):
            start, found = time.perf_counter(), []
            with production(config):
                for state in defect_states():
                    found += _state_records(check, config, state, exact)
            records += found
            for name in levels(CONFIGS[config][2]):
                worst = max((r for r in found if r.level == name), key=lambda r: r.error)
                print(f"{check} {config}: {len(found)} copies, largest gradient error just below the {name}: "
                      f"{worst.error:.1e} ({worst.where}) ({time.perf_counter() - start:.0f} s)", flush=True)
    return records


def _state_records(check: str, config: str, state: State, exact: dict[tuple[str, str], dict]) -> list[Record]:
    """Return the records of the reference copies of one state; *exact* keeps its float64 gradient."""
    wrt = inputs(state)
    case = make_case(check, state, config, wrt)
    correct, reference = case.measure()

    def record(values: tuple, jacobian: dict, other: dict, **options: Any) -> Record:
        return Record(check, config, state.group, state.label, *values, errors=gradient_errors(jacobian, other, wrt),
                      **options)

    if case.precision == "float64":
        exact[check, state.label] = reference
    found = []
    if (check, state.label) in exact:
        found.append(record(correct, reference, exact[check, state.label]))
    for defect in defects(state):
        if defect.start is None:
            with defect.change(0.0):
                found.append(record(*case.measure(), reference, defect=defect.name))
            continue
        size = defect.start
        for name, bound in levels(case.precision).items():
            # A correct float32 state can be above the level of the note.
            if correct[1] <= bound:
                size, values, jacobian = largest_change(case, defect, bound, size, correct[1])
                found.append(record(values, jacobian, reference, defect=defect.name, size=size, level=name))
    return found


# --------------------------------------------------------------------------- text
def limit(precision: str) -> float:
    """Return the limit of the code for a production solve in *precision* [-]."""
    value = viscous._residual_limit(precision)
    if value != adjoint._float64_check_limit({"precision_primal": precision}):
        raise RuntimeError("The two checks have different limits. The script measures one common limit.")
    return value


def _change(value: float) -> str:
    """Return a relative change as text, for example "1.3e-5" or "1"."""
    return "1" if value == 1.0 else _number(value)


def correct_table(records: Sequence[Record]) -> str:
    """Return the Markdown table of the correct states: one row for each group, all checks and devices together."""
    lines = ["| Correct states | States | float32: largest plain value | float32: largest `omega` "
             "| float64: largest plain value | float64: largest `omega` |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group, text in GROUPS.items():
        rows = [r for r in records if r.group == group]
        if not rows:
            continue
        cells = []
        for precision in ("float32", "float64"):
            part = [r for r in rows if r.precision == precision]
            cells += [_number(max(r.plain for r in part)), _number(max(r.omega for r in part))] if part else ["-", "-"]
        count = max(Counter((r.check, r.config) for r in rows).values())
        lines.append(f"| {text} | {count} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _worst(records: Sequence[Record]) -> str:
    """Return the largest gradient error of the records with its output, for example "2.4e-2 (CD)"."""
    if not records:
        return "-"
    worst = max(records, key=lambda r: r.error)
    return f"{_number(worst.error)} ({max(worst.errors, key=worst.errors.__getitem__)})"


def passing(records: Sequence[Record], precision: str, level: str) -> list[Record]:
    """Return the defective copies that the check of a production solve in *precision* passes at *level*."""
    bound = levels(precision)[level]
    return [r for r in records if r.precision == precision and r.defect is not None and r.omega <= bound]


def defect_table(records: Sequence[Record]) -> str:
    """Return the Markdown table of the defective copies: one row for each defect, both checks together."""
    lines = ["| Defect of the reference copy | float32 without the note: largest change that passes | Largest gradient error "
             "| float32 with the note: largest change that passes | Largest gradient error "
             "| float64: largest change that passes | Largest gradient error |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for defect in defect_names():
        rows = [r for r in records if r.defect == defect.name]
        cells = []
        for precision, level in LARGEST_ERROR:
            passed = passing(rows, precision, level)
            if defect.start is None:
                count = sum(r.precision == precision for r in rows)
                cells.append(f"{len(passed)} of {count} copies pass" if passed else "none")
            else:
                passed = [r for r in passed if r.level == level]
                sizes = sorted(r.size for r in passed)
                cells.append(" to ".join(dict.fromkeys(_change(size) for size in (*sizes[:1], *sizes[-1:]))) or "-")
            cells.append(_worst(passed))
        lines.append(f"| {defect.name} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _margin(value: float) -> str:
    """Return a ratio with two digits, for example "3.4", "390" or "4.7e5"."""
    return f"{float(f'{value:.2g}'):g}" if value < 1000.0 else f"{value:.1e}".replace("e+0", "e")


def check_limits(correct: Sequence[Record], copies: Sequence[Record]) -> None:
    """Stop when the measured values do not agree with the limits of the code and with ``LARGEST_ERROR``.

    Raises
    ------
    RuntimeError
        When a value is not finite, when a correct state is not below a limit,
        or when the gradient of a copy that passes has an error above
        ``LARGEST_ERROR``. The text on the limits would not be true.
    """
    if not all(np.isfinite(r.omega) for r in (*correct, *copies)):
        raise RuntimeError("A backward error is not a finite number.")
    for precision in ("float32", "float64"):
        states = [r for r in (*correct, *copies) if r.precision == precision and r.defect is None]
        top = max(states, key=lambda r: r.omega)
        if top.omega >= limit(precision):
            raise RuntimeError(f"The {precision} limit {limit(precision):g} refuses a correct state: {top.check} "
                               f"{top.config}, {top.where}: {top.omega:.3g}.")
    for (precision, level), largest in LARGEST_ERROR.items():
        passed = passing(copies, precision, level)
        if not passed:
            raise RuntimeError(f"No {precision} copy is below the level of the {level}.")
        above = [r for r in passed if not r.error <= largest]
        if above:
            worst = max(above, key=lambda r: r.error)
            raise RuntimeError(f"A {precision} copy that passes the level of the {level} has a gradient error above "
                               f"{largest:g}: {worst.check} {worst.config}, {worst.where}: {worst.error:.3g}.")


def _power(value: float) -> str:
    """Return a value with one digit as text, for example "1e-5"."""
    return f"{value:.0e}".replace("e-0", "e-")


def limit_text(correct: Sequence[Record], copies: Sequence[Record]) -> str:
    """Return the text on the two limits of the code, with the measured margins and errors (Markdown).

    It stops with the errors of :func:`check_limits`.
    """
    check_limits(correct, copies)
    lines = []
    floor = adjoint._ROW_SCALE_FLOOR
    for precision in ("float32", "float64"):
        bound = limit(precision)
        states = [r for r in correct if r.precision == precision]
        usual = [r for r in states if r.group not in WORST_CASES]
        top = max(states, key=lambda r: r.omega)
        text = (f"The largest `omega` in {len(states)} checks of correct states is {_number(top.omega)} ({top.label}). The "
                f"limit is {_margin(bound / top.omega)} times larger.")
        if top.group in WORST_CASES:
            other = max(usual, key=lambda r: r.omega)
            text += (f" Without the two worst cases of the round-off (the last two rows of the table) it is "
                     f"{_number(other.omega)} ({other.label}), and the limit is {_margin(bound / other.omega)} times larger.")
        former = [r for r in usual if r.plain > bound]
        lower = max(usual, key=lambda r: r.lower)
        items = [text, (
            f"Checks with a plain value above the limit, without the two worst cases: {len(former)}, of these "
            f"{sum(r.group == 'unloaded' for r in former)} for a wing at zero lift. With `phi` = {_power(0.1 * floor)} in place "
            f"of {_power(floor)}, the largest `omega` is {_number(lower.lower)}, and {sum(r.lower > bound for r in usual)} "
            "checks are above the limit.")]
        if precision == "float32":
            level = adjoint._RESIDUAL_FLOOR_FLOAT32
            items.append(f"Checks of correct states above the round-off floor of {_number(level)}, without the two worst cases: "
                         f"{sum(r.omega > level for r in usual)}. Their results have the note.")
        for level in levels(precision):
            passed = passing(copies, precision, level)
            worst = max(passed, key=lambda r: r.error)
            forces = max(max(r.errors["CL"], r.errors["Cm"]) for r in passed)
            items.append(f"The largest gradient error of a copy that passes{' without the note' if level == 'note' else ''} is "
                         f"{_number(worst.error)} ({worst.where}). For CL and Cm it is {_number(forces)}.")
        if precision == "float32":
            worst = max((r for r in copies if r.precision == precision and r.defect is None), key=lambda r: r.error)
            items.append(f"The float32 gradient of the correct copy differs from the float64 gradient by up to "
                         f"{_number(worst.error)} ({worst.where}).")
        lines += [f"* {precision}: the limit is {_limit(bound)}.", *(f"  * {item}" for item in items)]
    return "\n".join(lines)


def state_text() -> str:
    """Return the list of the states whose reference copies the script changes (Markdown)."""
    return "\n".join(f"* {state.label}" for state in defect_states())


def include_text(correct: Sequence[Record], copies: Sequence[Record], day: str) -> str:
    """Return the text of the include file of the theory manual."""
    states = defect_states()
    ground = sum(state.condition.h is not None for state in states)
    parts = {
        "gradient-check-correct": (
            f"Measured on {day} for both checks, with a float32 production solve on the GPU and a float64 production solve "
            f"on the CPU and on the GPU:\n\n{correct_table(correct)}"),
        "gradient-check-defects": (
            f"Measured on {day} for both checks, on {len(states)} states ({ground} of them in ground effect), with a "
            f"float32 production solve on the GPU and a float64 production solve on the CPU:\n\n{defect_table(copies)}"),
        "gradient-check-states": state_text(),
        "gradient-check-limits": limit_text(correct, copies),
    }
    blocks = ["<!-- Generated by validation/gradient_check_scale.py. -->"]
    blocks += [f"<!-- {key}:start -->\n{body}\n<!-- {key}:end -->" for key, body in parts.items()]
    return "\n\n".join(blocks) + "\n"


# --------------------------------------------------------------------------- command line
def report(correct: Sequence[Record], copies: Sequence[Record], day: str, complete: bool, write: bool) -> int:
    """Print the tables and the text; with *write* make the include file. Return 0, or 1 without all records."""
    print(f"\n{correct_table(correct)}\n\n{defect_table(copies)}")
    if complete:
        print(f"\n{limit_text(correct, copies)}", flush=True)
    if write and not complete:
        print("--write needs both checks, all production configurations and all random wings.")
        return 1
    if write:
        INCLUDE.write_text(include_text(correct, copies, day), encoding="utf-8", newline="\n")
        print(f"Wrote {INCLUDE.name}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the measurement; return 0, or 1 when the include file cannot be written."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("--checks", type=lambda s: _names(s, tuple(CHECKS)), default=tuple(CHECKS),
                        help="Comma-separated checks (default: all).")
    parser.add_argument("--configs", type=lambda s: _names(s, tuple(CONFIGS)), default=tuple(CONFIGS),
                        help="Comma-separated production configurations (default: all).")
    parser.add_argument("--wings", type=int, default=RANDOM_WINGS, help="Number of random wings.")
    parser.add_argument("--write", action="store_true", help="Write docs/_gradient_check_scale.inc (needs a GPU).")
    parser.add_argument("--json", default=None, help="Write every record to this JSON file.")
    parser.add_argument("--records", default=None, help="Read the records of this file of --json; measure nothing.")
    args = parser.parse_args(argv)
    if args.records is not None:
        data = json.loads(Path(args.records).read_text(encoding="utf-8"))
        return report([Record(**r) for r in data["correct"]], [Record(**r) for r in data["copies"]], data["measured"],
                      data["complete"], args.write)
    configs = args.configs
    if not gpu.available():
        configs = tuple(c for c in configs if c.startswith("cpu"))
        print(f"The GPU pipelines cannot run ({gpu.unavailable_reason()}): the GPU configurations are skipped.")
    complete = set(args.checks) == set(CHECKS) and set(configs) == set(CONFIGS) and args.wings == RANDOM_WINGS
    if args.write and not complete:
        print("--write needs both checks, all production configurations and all random wings. Nothing is measured.")
        return 1
    print(f"ventorum {vt.__version__}: {Path(vt.__file__).resolve()}", flush=True)
    correct = measure_correct(args.checks, configs, args.wings)
    copies = measure_defects(args.checks, configs)
    day = date.today().isoformat()
    if args.json is not None:
        data = {"measured": day, "complete": complete, "correct": [dataclasses.asdict(r) for r in correct],
                "copies": [dataclasses.asdict(r) for r in copies]}
        Path(args.json).write_text(json.dumps(data, indent=1), encoding="utf-8")
    return report(correct, copies, day, complete, args.write)


if __name__ == "__main__":
    sys.exit(main())
