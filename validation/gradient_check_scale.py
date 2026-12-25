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
magnitudes of the two parts.

Correct states
--------------
For each state the script gives the backward error with the scale ``|A|`` and
with the scale of the parts. The groups are:

* ``random``: random wings from a fixed seed (sweep -20 to 60 deg, taper,
  dihedral, twist, sideslip, mesh, both control-point rules), in free air and
  at h/c 0.02 to 1. The script leaves out a wing that touches the ground.
* ``ground``: h/c 0.01 to 0.03 with coarse and with fine meshes.
* ``surfaces``: a wing with a tail, and two wings 10 mm and 1 mm apart.
* ``lines``: lifting lines with up to 500 strips.
* ``sweep``: the worst case of the float32 round-off, for a sweep of 60 to
  80 deg and 8 to 32 chordwise rows (float32 production solve only). The last
  control point of the root strip has the same x as the end of the chordwise
  leg at the inner side of this strip. It is then at the distance
  ``c / (4 n_c tan(sweep))`` from this end. The float32 vector from the end of
  the leg has an error that is relative to the length of the leg.

Defective copies
----------------
The script changes the reference copy on purpose, with several sizes of each
defect: one entry of the matrix, the sign of one entry, the ground image
(missing, wrong sign, one panel missing, wrong strength), the vortex core and
the height. It compares the gradient of the defective copy with the gradient of
the correct copy of the same production state. The error is relative to the
largest derivative of each output. A copy is harmful when this error is above
the tolerance of the gradients: 1e-3 for a float32 and 1e-6 for a float64
production solve.

The script stops with an error when a correct state is above a limit of the
code, when a harmful copy passes in float64, or when a harmful copy passes in
float32 without the note on the round-off floor. ``--write`` puts the tables
into ``docs/_gradient_check_scale.inc``. It needs an NVIDIA GPU. ``--json FILE``
keeps the measured values, and ``--records FILE`` makes the tables from such a
file again without a measurement. Do not type the numbers into a document by
hand. The float32 values depend on the GPU: they change in the leading digits
with another GPU or driver. All angles of the cases are in deg.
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

#: Configurations of the defective copies: one float32 and one float64 production solve.
DEFECT_CONFIGS = ("cpu-float64", "gpu-float32")

#: Gradient error [-] above which a defective copy is harmful: the default tolerance of ``check_gradients``.
HARMFUL = {"float32": 1e-3, "float64": 1e-6}

#: Number of random wings and their seed.
RANDOM_WINGS = 200
SEED = 1

#: Groups of the correct states and their text in the table.
GROUPS = {
    "random": "Random wings, sweep -20 to 60 deg, free air and h/c 0.02 to 1",
    "ground": "Wings at h/c 0.01 to 0.03",
    "surfaces": "Wing and tail, and two wings 10 mm and 1 mm apart",
    "lines": "Lifting lines with up to 500 strips, free air and h/c 1.5",
    "sweep": "Worst case of a high sweep: 60 to 80 deg, 8 to 32 chordwise rows",
}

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
    entry_scale: float
    """Backward error with the scale ``|A|`` [-]."""
    omega: float
    """Backward error with the scale of the two parts [-]: the value of the check."""
    defect: str | None = None
    size: float | None = None
    """Relative change of the defect [-], or None for a defect with one size only."""
    error: float = float("nan")
    """Largest difference of the gradient from that of the correct copy [-]."""

    @property
    def precision(self) -> str:
        """Return the precision of the production solve."""
        return CONFIGS[self.config][2]

    @property
    def harmful(self) -> bool:
        """Return True when the error of the gradient is above its tolerance."""
        return not self.error <= HARMFUL[self.precision]

    @property
    def where(self) -> str:
        """Return the text of the defect (if any) and of the state."""
        defect = [] if self.defect is None else [self.defect.lower()]
        return ", ".join([*defect, *([] if self.size is None else [_size(self.size)]), self.label])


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


def line_states() -> list[State]:
    """Return linear and nonlinear lifting lines, in free air and at h/c 1.5."""
    return [
        State("lines", f"{solver} lifting line, {n} strips, {_air(h)}", surface(sweep_deg=15.0), flight(4.0, h, beta),
              SolverSettings(solver_type=solver, n_panels=n, tolerance=1e-12))
        for solver in ("linear", "nonlinear") for n in (20, 100, 500) for h, beta in ((None, 3.0), (1.5, 0.0))
        if solver == "linear" or n < 500
    ]


def correct_states(count: int = RANDOM_WINGS) -> list[State]:
    """Return all states of the first part."""
    return [*random_states(count), *ground_states(), *sweep_states(), *surface_states(), *line_states()]


def defect_states() -> list[State]:
    """Return the states whose reference copies the script changes."""
    swept = {"semi_span": 4.0, "tip": 0.5, "sweep_deg": 25.0, "dihedral_deg": 3.0}
    wing = {"semi_span": 3.5, "tip": 0.7}
    line = SolverSettings(solver_type="linear", n_panels=20)
    cases = [
        ("rectangular wing", surface(semi_span=4.0, tip=1.0), flight(5.0), lattice(12, 4)),
        ("swept wing in sideslip", surface(**swept), flight(5.0, None, 3.0), lattice(16, 4, False)),
        ("sweep 60 deg", surface(semi_span=3.0, tip=0.4, sweep_deg=60.0), flight(6.0), lattice(20, 8)),
        ("wing and tail", wing_and_tail(), flight(5.0), lattice(12, 2)),
        ("lifting line", surface(sweep_deg=15.0), flight(5.0), line),
        ("lifting line", surface(), flight(5.0, 1.5), line),
        ("swept wing", surface(**swept), flight(4.0, 1.0), lattice(16, 4)),
        ("wing and tail", wing_and_tail(), flight(2.0, 0.3), lattice(12, 4)),
        ("tapered wing", surface(**wing), flight(2.0, 0.1), lattice(16, 6)),
        ("tapered wing", surface(**wing), flight(1.0, 0.05), lattice(16, 8)),
        ("swept wing in sideslip", surface(semi_span=3.0, tip=0.6, sweep_deg=20.0), flight(0.5, 0.03, 2.0), lattice(12, 6)),
        ("tapered wing", surface(**wing), flight(1.0, 0.02), lattice(24, 8, False)),
        ("tapered wing", surface(**wing), flight(1.0, 0.02), lattice(10, 4, False)),
    ]
    return [State("defects", f"{name}, {_air(condition.h)}", geometry, condition, settings)
            for name, geometry, condition, settings in cases]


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


def defects(ground: bool) -> list[tuple[str, float | None, Callable[[], contextlib.AbstractContextManager]]]:
    """Return (name, relative change, function that makes the change) of all defects.

    *ground* adds the defects of the ground image and of the height. The
    relative change is None for a defect with one size only.
    """
    out: list = []
    for kind, sizes in (("large", (1e-1, 1e-2, 1e-3, 1e-4, 1e-5)), ("median", (1.0, 1e-1, 1e-2, 1e-3))):
        out += [(f"One {kind} entry of the matrix", s, lambda k=kind, s=s: _entry(k, 1.0 + s)) for s in sizes]
    out += [(f"Sign of one {kind} entry", None, lambda k=kind: _entry(k, -1.0)) for kind in ("large", "median")]
    out += [("Radius of the vortex cores", s, lambda s=s: _vortices(_core(1.0 + s)))
            for s in (-1.0, 1.0, 1e-1, 1e-2, 1e-3, 1e-4)]
    if ground:
        out += [
            ("No ground image", None, lambda: _vortices(_image_strength(0.0))),
            ("Wrong sign of the ground image", None, lambda: _vortices(_image_strength(-1.0))),
            ("Ground image of one panel missing", None, lambda: _vortices(_one_image_missing)),
        ]
        out += [("Strength of the ground image", s, lambda s=s: _vortices(_image_strength(1.0 + s)))
                for s in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9)]
        out += [("Height", s, lambda s=s: _height(1.0 + s)) for s in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)]
    return out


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


class InviscidCase:
    """The production state of an inviscid gradient and its reference copy."""

    def __init__(self, state: State, wrt: tuple[str, ...]) -> None:
        self.wrt = wrt
        self.prep = adjoint._prepare_case(state.geometry, state.condition, state.settings, "body", wrt, OUTPUTS)
        self.precision = self.prep["precision_primal"]
        self.device = self.prep["device"]

    def values(self) -> tuple[float, float]:
        """Return the backward error with the scale ``|A|`` and with the scale of the parts [-]."""
        matrix, rhs, g, terms = adjoint.float64_check_system(self.prep, with_terms=True)
        return tuple(adjoint._state_backward_error(self.prep, matrix, rhs, g, terms, level)
                     for level in (float("inf"), -1.0))

    def measure(self) -> tuple[tuple[float, float], dict]:
        """Return the two backward errors and the gradient. The checks refuse nothing."""
        with _replaced(adjoint, "_forward_check", lambda *args: 0.0):
            _, jacobian, _, _ = adjoint._adjoint_solve(self.prep, self.wrt, lambda out: [(k, out[k]) for k in OUTPUTS])
        return self.values(), jacobian


class ViscousCase:
    """The production state of a V1 gradient and its reference copy."""

    def __init__(self, state: State, wrt: tuple[str, ...]) -> None:
        self.wrt = wrt
        section = polar(5.1, -1.5, stall_deg=30.0, end_deg=45.0)
        self.prep, self.state = viscous._prepare_viscous(
            state.geometry, state.condition, state.settings, section, "body", wrt, OUTPUTS, "auto",
            "one_variable", 50, 1e-10, 1.0)
        self.precision = self.prep["precision_primal"]
        self.device = self.prep["device"]

    def measure(self, outputs: tuple[str, ...] = OUTPUTS) -> tuple[tuple[float, float], dict]:
        """Return the two backward errors and the gradient. The checks refuse nothing."""
        real = viscous._coupling_backward_errors
        seen: list[tuple[float, float]] = []

        def record(*args: Any) -> tuple[float, float]:
            # The last argument is the level below which the parts are not necessary.
            seen.append(tuple(float(np.max(real(*args[:-1], level))) for level in (float("inf"), -1.0)))
            return 0.0, 0.0

        with (_replaced(viscous, "_coupling_backward_errors", record),
              _replaced(viscous, "_forward_difference", lambda *args: 0.0)):
            jacobian, _ = viscous._viscous_pass(self.prep, self.state, self.wrt, outputs)
        return seen[-1], jacobian

    def values(self) -> tuple[float, float]:
        """Return the backward error with the scale ``|A|`` and with the scale of the parts [-]."""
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
            print(f"{check} {config}: {len(found)} correct states, largest value with |A| "
                  f"{max(r.entry_scale for r in found):.1e}, with the parts {max(r.omega for r in found):.1e} "
                  f"({time.perf_counter() - start:.0f} s)", flush=True)
    return records


def gradient_error(jacobian: dict, reference: dict, wrt: tuple[str, ...]) -> float:
    """Return the largest difference of two gradients, relative to the largest derivative of each output [-]."""
    worst = 0.0
    for name in OUTPUTS:
        exact = np.array([float(reference[name][key]) for key in wrt])
        change = np.array([float(jacobian[name][key]) for key in wrt]) - exact
        worst = max(worst, float(np.max(np.abs(change)) / np.max(np.abs(exact))))
    return worst


def measure_defects(checks: Sequence[str], configs: Sequence[str]) -> list[Record]:
    """Return one record for each defective copy, check and configuration."""
    records = []
    for check in checks:
        for config in (c for c in DEFECT_CONFIGS if c in configs):
            start, found = time.perf_counter(), []
            with production(config):
                for state in defect_states():
                    ground = state.condition.h is not None
                    wrt = ("alpha", "V_inf", "h") if ground else ("alpha", "V_inf")
                    case = make_case(check, state, config, wrt)
                    reference = case.measure()[1]
                    for name, size, change in defects(ground):
                        with change():
                            values, jacobian = case.measure()
                        found.append(Record(check, config, state.group, state.label, *values, name, size,
                                            gradient_error(jacobian, reference, wrt)))
            records += found
            passed = [r for r in found if r.omega <= limit(r.precision)]
            print(f"{check} {config}: {len(found)} defective copies, {len(passed)} pass, their largest gradient error "
                  f"{max(r.error for r in passed):.1e} ({time.perf_counter() - start:.0f} s)", flush=True)
    return records


# --------------------------------------------------------------------------- text
def limit(precision: str) -> float:
    """Return the limit of the code for a production solve in *precision* [-]."""
    value = viscous._residual_limit(precision)
    if value != adjoint._float64_check_limit({"precision_primal": precision}):
        raise RuntimeError("The two checks have different limits. The script measures one common limit.")
    return value


def _size(value: float) -> str:
    """Return a relative change as text, for example "1e-3" or "1"."""
    return f"{value:g}" if abs(value) >= 1.0 else f"{value:.0e}".replace("e-0", "e-")


def correct_table(records: Sequence[Record]) -> str:
    """Return the Markdown table of the correct states: one row for each group, all checks and devices together."""
    lines = ["| Correct states | States | float32: largest value with `\\|A\\|` | float32: largest `omega` "
             "| float64: largest value with `\\|A\\|` | float64: largest `omega` |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for group, text in GROUPS.items():
        rows = [r for r in records if r.group == group]
        if not rows:
            continue
        cells = []
        for precision in ("float32", "float64"):
            part = [r for r in rows if r.precision == precision]
            cells += [_number(max(r.entry_scale for r in part)), _number(max(r.omega for r in part))] if part else ["-", "-"]
        count = max(Counter((r.check, r.config) for r in rows).values())
        lines.append(f"| {text} | {count} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _passes(records: Sequence[Record]) -> str:
    """Return two table cells: the copies that pass of all copies, and the largest gradient error of those."""
    passed = [r for r in records if r.omega <= limit(r.precision)]
    worst = _number(max(r.error for r in passed)) if passed else "-"
    return f"{len(passed)} of {len(records)} | {worst}"


def defect_table(records: Sequence[Record]) -> str:
    """Return the Markdown table of the defective copies: one row for each defect and size, both checks together."""
    lines = ["| Defect of the reference copy | Relative change | float32: copies that pass | Largest gradient error "
             "of these | float64: copies that pass | Largest gradient error of these |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for name, size, _ in defects(True):
        cells = [_passes([r for r in records if (r.defect, r.size, r.precision) == (name, size, precision)])
                 for precision in ("float32", "float64")]
        lines.append(f"| {name} | {'-' if size is None else _size(size)} | {' | '.join(cells)} |")
    return "\n".join(lines)


def _margin(value: float) -> str:
    """Return a ratio with two digits, for example "3.4", "390" or "4.7e5"."""
    return f"{float(f'{value:.2g}'):g}" if value < 1000.0 else f"{value:.1e}".replace("e+0", "e")


def limit_text(correct: Sequence[Record], copies: Sequence[Record]) -> str:
    """Return the text on the two limits of the code, with the measured margins (Markdown).

    Raises
    ------
    RuntimeError
        When a correct state is above a limit, when a harmful copy passes in
        float64, or when a harmful copy passes in float32 below the
        round-off floor (without a note). The text would not be true.
    """
    lines = []
    floor = adjoint._RESIDUAL_FLOOR_FLOAT32
    for precision in ("float32", "float64"):
        bound = limit(precision)
        states = [r for r in correct if r.precision == precision]
        rows = [r for r in copies if r.precision == precision]
        if not all(np.isfinite(r.omega) for r in (*states, *rows)):
            raise RuntimeError("A backward error is not a finite number.")
        top = max(states, key=lambda r: r.omega)
        passed = [r for r in rows if r.omega <= bound]
        harmful = [r for r in rows if r.harmful]
        low = min(harmful, key=lambda r: r.omega)
        silent = [r for r in harmful if r.omega <= (floor if precision == "float32" else bound)]
        if top.omega >= bound or silent:
            wrong = top if top.omega >= bound else silent[0]
            raise RuntimeError(f"The {precision} limit {bound:g} does not separate the correct states from the defective "
                               f"copies: {wrong.check} {wrong.config}, {wrong.where}: {wrong.omega:.3g}.")
        worst = max(passed, key=lambda r: r.error)
        text = (
            f"* {precision}: the limit is {_limit(bound)}. The largest `omega` in {len(states)} checks of correct states "
            f"is {_number(top.omega)} ({top.label}): the limit is {_margin(bound / top.omega)} times larger.")
        if top.group == "sweep":
            usual = max((r for r in states if r.group != "sweep"), key=lambda r: r.omega)
            text += (f" Without the worst case of a high sweep it is {_number(usual.omega)} ({usual.label}): the limit is "
                     f"{_margin(bound / usual.omega)} times larger.")
        text += (f" {len(rows) - len(passed)} of {len(rows)} defective copies are refused. The largest gradient error of a "
                 f"copy that passes is {_number(worst.error)} ({worst.where}).")
        text += (f" The smallest `omega` of a copy with a gradient error above {_size(HARMFUL[precision])} is "
                 f"{_number(low.omega)} ({low.where}).")
        if precision == "float32":
            above = [r for r in states if r.omega > floor]
            former = [r for r in states if r.entry_scale > floor]
            text += (f" Number of such copies that pass: {sum(r.omega <= bound for r in harmful)}. Each of them gets the "
                     f"note, because its `omega` is above the round-off floor of {_number(floor)}. Number of correct "
                     f"states above this floor, without the worst case of a high sweep: "
                     f"{sum(r.group != 'sweep' for r in above)}. With the scale `|A|` this number is "
                     f"{sum(r.group != 'sweep' for r in former)}.")
        lines.append(text)
    return "\n".join(lines)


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
        print(f"\n{limit_text(correct, copies)}")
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
