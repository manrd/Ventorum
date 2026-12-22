"""Measure the backward errors of the V1 production state, and write the table of the theory manual.

Each V1 gradient checks that its production state solves the lattice system of
the reference copy (see "Backward-error check of the V1 state" in
``docs/theory/gradients.md``). This script measures the values of that check.

It uses correct reference copies and defective copies. A defective copy has a
defect that the script makes on purpose: the control-point shift
``a0 / (2 pi)`` on a lattice with fixed control points, or the section slope
rows of the inviscid fixed-point solve. The script switches the refusal of the
check off, so that it can also measure the defective copies.

The case groups are:

* ``usual``: vortex lattices with fixed and with shifted control points and
  linear lifting lines, in free air and in ground effect (sweep, camber,
  flap, twist, dihedral with sideslip, tail, fin, body rates, Mach 0.3);
* ``stall``: post-stall states of a wing with twist and a flap. The table counts
  only the converged states with each strip inside its polar table;
* ``sweep``: leading-edge sweep of 75 and 80 deg, 8 chordwise rows;
* ``close``: two wings with a vertical gap of 10 mm and of 1 mm;
* ``ground``: h/c from 0.02 to 0.05, 8 chordwise rows;
* ``coarse``: h/c 0.02 with only 2 or 4 chordwise rows;
* ``shift``, ``rows``, ``rows_2pi``: the defective copies at 5 deg;
* ``zero``: the defective copies where the circulation is zero (a wing at zero
  lift, and a fin at zero sideslip).

The production configurations are ``cpu-float64``, ``gpu-float64`` and
``gpu-float32``. The script skips the GPU configurations when the GPU
pipelines cannot run. ``--write`` needs all of them. The last column of the
table is the largest relative difference of the gradient: for a correct copy
from the gradient of the CPU in float64, and for a defective copy from the
gradient of the correct copy. A post-stall solve in float32 can return
another branch than the solve in float64. Such a pair of states has no
difference in this column.

With all groups and configurations the script also checks the two limits of the
code. It stops with an error when a limit does not separate the correct states
from the defects. The ``coarse`` group is not a part of this test: the text of
the manual gives the number of its states above the float32 limit.

The script prints its numbers and ``--write`` puts them into
``docs/_v1_backward_error.inc``. Do not type them into a document by hand. The
float32 values depend on the GPU: they change in the leading digits with
another GPU or driver. All angles of the cases are in deg. One function
converts them to rad.

Usage
-----
    python validation/v1_backward_error.py
    python validation/v1_backward_error.py --groups ground,rows_2pi --configs gpu-float32
    python validation/v1_backward_error.py --write
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import re
import sys
import time
import warnings
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.core.datatypes import (
    Aircraft,
    ControlSurface,
    FlightCondition,
    LiftingSurface,
    LinearAirfoil,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.sensitivity import adjoint, viscous
from ventorum.sensitivity.errors import GradientScopeError
from ventorum.solvers.vlm_settings import VLMSettings

#: Root of the source tree that holds this script.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: The include file of the theory manual that ``--write`` makes.
INCLUDE = REPO_ROOT / "docs" / "_v1_backward_error.inc"

#: Production configurations: name -> (device setting, GPU precision setting).
CONFIGS = {
    "cpu-float64": ("cpu", "float64"),
    "gpu-float64": ("gpu", "float64"),
    "gpu-float32": ("gpu", "float32"),
}

#: Section lift slope of a flat plate [1/rad].
TWO_PI = 2.0 * np.pi

#: Free-stream speed of all cases [m/s].
V_INF = 40.0

#: Groups with a correct reference copy that the float32 limit must accept.
ACCEPTED = ("usual", "stall", "sweep", "close", "ground")

#: Groups with a defective reference copy that both limits must refuse.
REFUSED = ("shift", "rows", "rows_2pi", "zero")


@dataclasses.dataclass
class Case:
    """One case: the geometry, the flight condition, the settings and the polars.

    *defect* is None for a correct reference copy, ``"shift"`` for the
    control-point shift and ``"rows"`` for the section slope rows.
    """

    label: str
    geometry: Any
    condition: FlightCondition
    settings: SolverSettings
    polars: Any
    wrt: tuple[str, ...] = ("alpha",)
    outputs: tuple[str, ...] = ("CL", "CD", "Cm")
    defect: str | None = None


@dataclasses.dataclass
class Record:
    """The measured values of one case in one production configuration (backward errors [-])."""

    group: str
    label: str
    config: str
    state: float = float("nan")
    response: float = float("nan")
    values: dict | None = None
    gradient: dict | None = None
    difference: float = float("nan")
    outside: int = 0
    post_stall: int = 0
    error: str | None = None

    @property
    def omega(self) -> float:
        """Return the value of the check [-]: the larger of the two backward errors."""
        return float(np.max([self.state, self.response]))


# --------------------------------------------------------------------------- cases
def polar(slope: float, alpha_l0_deg: float = 0.0, stall_deg: float = 10.0, end_deg: float = 25.0,
          drop: float = 1.5) -> TabulatedAirfoil:
    """Return a section polar with a sharp lift peak.

    Parameters
    ----------
    slope : float
        Lift slope [1/rad].
    alpha_l0_deg : float
        Zero-lift angle [deg].
    stall_deg : float
        Angle of the lift peak above the zero-lift angle [deg].
    end_deg : float
        Last angle of the table [deg].
    drop : float
        Magnitude of the negative lift slope after the peak [1/rad].
    """
    alpha = np.radians(np.linspace(-14.0, end_deg, 157))
    a, stall = alpha - np.radians(alpha_l0_deg), np.radians(stall_deg)
    cl = np.where(a <= stall, slope * a, slope * stall - drop * (a - stall))
    cd = np.where(a <= stall, 0.01 + 0.005 * a**2, 0.01 + 0.005 * stall**2 + 0.4 * (a - stall))
    return TabulatedAirfoil(name="Polar", alpha=alpha, Cl_data=cl, Cd_data=cd, Cm_data=-0.1 - 0.05 * a, Re=1e6)


def surface(name: str = "Wing", *, semi_span: float = 3.0, root: float = 1.0, tip: float = 0.5, a0: float = 5.5,
            sweep_deg: float = 0.0, dihedral_deg: float = 0.0, twist_deg: float = 0.0, alpha_l0_deg: float = 0.0,
            flap_deg: float = 0.0, shape: str | None = None, position: tuple[float, float, float] = (0.0, 0.0, 0.0),
            **options: Any) -> LiftingSurface:
    """Return a surface. The angles are in deg, and this function converts them to rad.

    *twist_deg* is the twist of the root section. The tip section has the
    opposite twist. *a0* is the section lift slope of the wing airfoils
    [1/rad]. A flap has its hinge at 70 percent of the chord. The lengths are in m.
    """
    extra = {} if shape is None else {"shape": shape}
    sections = [
        WingSection(y_frac=y, chord=chord, twist=float(np.radians(twist)),
                    airfoil=LinearAirfoil(a0=a0, alpha_L0=float(np.radians(alpha_l0_deg))), **extra)
        for y, chord, twist in ((0.0, root, twist_deg), (1.0, tip, -twist_deg))
    ]
    wing = LiftingSurface(name=name, semi_span=semi_span, sections=sections, sweep_le=float(np.radians(sweep_deg)),
                          dihedral=float(np.radians(dihedral_deg)), position=np.array(position, dtype=float), **options)
    if flap_deg:
        wing.controls = [ControlSurface(name="flap", eta_start=0.1, eta_end=0.5, hinge_x_c=0.7,
                                        deflection=float(np.radians(flap_deg)), symmetric=True)]
    return wing


def flight(alpha_deg: float, h: float | None = None, beta_deg: float = 0.0, **options: Any) -> FlightCondition:
    """Return a flight condition. The angles are in deg and the height *h* of the reference point is in m."""
    return FlightCondition(V_inf=V_INF, alpha=float(np.radians(alpha_deg)), beta=float(np.radians(beta_deg)), h=h,
                           **options)


def _air(h: float | None) -> str:
    """Return the text of a height [m] (None: free air)."""
    return "free air" if h is None else f"h {h:g} m"


def _slope(a0: float) -> str:
    """Return the text of a section slope [1/rad]."""
    return "2 pi" if np.isclose(a0, TWO_PI) else f"{a0:g}"


def lattice(n_panels: int, n_chord: int, fixed: bool = True) -> VLMSettings:
    """Return the settings of a vortex lattice (panels per semi-span, chordwise rows)."""
    return VLMSettings(solver_type="vlm", n_panels=n_panels, n_chord=n_chord, fixed_control_points=fixed)


def wing_and_fin(fin_slope: float) -> tuple[Aircraft, dict[str, TabulatedAirfoil]]:
    """Return a rectangular wing with a swept fin (section slope *fin_slope* [1/rad]) and their polars."""
    fin = surface("Fin", semi_span=0.8, root=0.6, tip=0.35, a0=fin_slope, sweep_deg=30.0, dihedral_deg=90.0,
                  position=(3.0, 0.0, 0.0), is_symmetric=False, n_panels=4)
    wing = surface("Wing", semi_span=3.5, tip=1.0, a0=TWO_PI)
    return Aircraft(name="WingFin", surfaces=[wing, fin]), {"Wing": polar(5.1, -1.5), "Fin": polar(5.7)}


def usual_cases() -> list[Case]:
    """Return usual lattices and lifting lines, with both control-point rules."""
    cases = []
    kinds = {
        "rectangular": ({"tip": 1.0, "semi_span": 4.0}, 0.0),
        "tapered": ({}, 0.0),
        "swept": ({"sweep_deg": 25.0, "dihedral_deg": 3.0}, 0.0),
        "cambered": ({"tip": 0.7, "shape": "4412"}, -4.0),
        "twist and flap": ({"tip": 0.6, "sweep_deg": 15.0, "dihedral_deg": 4.0, "twist_deg": 2.0, "flap_deg": 8.0,
                            "alpha_l0_deg": -2.0}, -2.0),
    }
    for name, (options, zero_lift) in kinds.items():
        for fixed in (True, False):
            for n_panels, n_chord in ((12, 2), (24, 4), (60, 6)):
                for h in (None, 0.8):
                    if h is not None and n_panels == 60:
                        continue
                    cases.append(Case(f"{name} {n_panels} x {n_chord}, {'fixed' if fixed else 'shifted'} points, {_air(h)}",
                                      surface(**options), flight(4.0, h), lattice(n_panels, n_chord, fixed),
                                      polar(5.1, zero_lift)))
    dihedral = {"semi_span": 4.0, "tip": 0.6, "sweep_deg": 10.0, "dihedral_deg": 6.0}
    tail = surface("Tail", semi_span=1.2, root=0.5, tip=0.35, position=(3.5, 0.0, 0.3), n_panels=5)
    plane = Aircraft(name="Plane", surfaces=[surface(), tail])
    with_fin, fin_polars = wing_and_fin(4.4)
    cases += [
        Case("sideslip 3 deg", surface(**dihedral), flight(5.0, beta_deg=3.0), lattice(12, 3), polar(5.1),
             wrt=("alpha", "beta")),
        Case("body rates", surface(**dihedral), flight(5.0, beta_deg=3.0, p=0.8, q=0.4, r=0.3), lattice(12, 3),
             polar(5.1), wrt=("alpha", "beta", "reference")),
        Case("Mach 0.3", surface(), flight(5.0, mach=0.3), lattice(12, 4), polar(5.1)),
        Case("wing and tail", plane, flight(5.0), lattice(12, 2), polar(5.1)),
        Case("wing and fin, no sideslip", with_fin, flight(4.0), lattice(7, 3), fin_polars, wrt=("beta",),
             outputs=("CY", "Cn")),
    ]
    for n_panels, options in ((16, {}), (80, {"sweep_deg": 25.0}), (200, {})):
        for h in (None, 2.0):
            cases.append(Case(f"lifting line, {n_panels} strips, {_air(h)}", surface(**options), flight(4.0, h),
                              SolverSettings(solver_type="linear", n_panels=n_panels), polar(5.1)))
    return cases


def stall_cases() -> list[Case]:
    """Return a wing with twist (2 and 5 deg) and a flap (8 deg), from 10 to 22 deg angle of attack."""
    cases = []
    section = polar(5.5, -2.0, stall_deg=11.0, end_deg=60.0, drop=1.2)
    for twist in (2.0, 5.0):
        wing = surface(semi_span=4.0, tip=0.6, sweep_deg=15.0, dihedral_deg=4.0, twist_deg=twist, flap_deg=8.0,
                       alpha_l0_deg=-2.0)
        for n_panels, n_chord in ((12, 4), (24, 3), (40, 8)):
            for h in (None, 2.2):
                for alpha in (10.0, 12.0, 14.0, 16.0, 19.0, 22.0):
                    if n_panels == 40 and (h is not None or alpha not in (10.0, 14.0)):
                        continue
                    cases.append(Case(f"twist {twist:g} deg, {n_panels} x {n_chord}, {_air(h)}, {alpha:g} deg", wing,
                                      flight(alpha, h), lattice(n_panels, n_chord), section, outputs=("CL",)))
    return cases


def sweep_cases() -> list[Case]:
    """Return lattices with 75 and 80 deg of sweep and 8 chordwise rows."""
    return [
        Case(f"sweep {sweep:g} deg, taper ratio {tip:g}, {n} x 8, {'fixed' if fixed else 'shifted'} points",
             surface(semi_span=3.5, tip=tip, sweep_deg=sweep), flight(6.0), lattice(n, 8, fixed), polar(5.1, -1.5))
        for sweep in (75.0, 80.0) for tip in (0.7, 0.2) for n in (10, 20, 40) for fixed in (True, False)
    ]


def close_cases() -> list[Case]:
    """Return two equal swept wings, one above the other, with a gap of 10 mm and of 1 mm."""
    cases = []
    for gap in (0.01, 0.001):
        lower, upper = (surface(name, semi_span=3.5, tip=0.4, sweep_deg=25.0, position=(0.0, 0.0, z))
                        for name, z in (("Lower", 0.0), ("Upper", gap)))
        for fixed in (True, False):
            for n_panels, n_chord in ((7, 4), (16, 8)):
                cases.append(Case(
                    f"two wings {1e3 * gap:g} mm apart, {n_panels} x {n_chord} panels, "
                    f"{'fixed' if fixed else 'shifted'} control points",
                    Aircraft(name="Pair", surfaces=[lower, upper]), flight(4.0), lattice(n_panels, n_chord, fixed),
                    polar(5.1, -1.5)))
    return cases


def ground_cases(rows: Sequence[int], heights: Sequence[float]) -> list[Case]:
    """Return lattices with *rows* chordwise rows near the ground. The heights are h/c of the root chord."""
    cases = []
    for h in heights:
        for n_chord in rows:
            for tip in (1.0, 0.7, 0.5):
                for n in (6, 10, 16, 24):
                    for alpha in (0.2, 1.0):
                        fixed = (n + n_chord) % 4 != 0
                        cases.append(Case(
                            f"h/c {h:g}, taper ratio {tip:g}, {alpha:g} deg, {n} x {n_chord} panels, "
                            f"{'fixed' if fixed else 'shifted'} control points",
                            surface(semi_span=3.5, tip=tip), flight(alpha, h), lattice(n, n_chord, fixed),
                            polar(5.1, -1.5)))
    return cases


def defect_cases(defect: str, slopes: Sequence[float]) -> list[Case]:
    """Return lattices with fixed control points and a defective reference copy, at 5 deg."""
    kinds = {
        "tapered": ({}, 2, 0.0),
        "swept": ({"sweep_deg": 20.0}, 2, 0.0),
        "cambered": ({"tip": 1.0, "semi_span": 4.0, "shape": "4412"}, 4, -4.0),
        "flapped": ({"tip": 1.0, "semi_span": 4.0, "flap_deg": 6.0}, 4, 0.0),
        "dihedral": ({"semi_span": 4.0, "tip": 0.6, "sweep_deg": 10.0, "dihedral_deg": 6.0}, 3, 0.0),
    }
    return [
        Case(f"{name} wing, section slope {_slope(a0)}, {_air(h)}", surface(a0=a0, **options), flight(5.0, h),
             lattice(12, n_chord), polar(5.1, zero_lift), defect=defect)
        for name, (options, n_chord, zero_lift) in kinds.items() for a0 in slopes for h in (None, 0.8)
    ]


def zero_cases() -> list[Case]:
    """Return defective copies where the circulation of the defective part is zero."""
    cases = []
    for defect, a0, fin_slope in (("shift", 4.0, 4.4), ("rows", 5.5, 4.4), ("rows", TWO_PI, TWO_PI)):
        cases.append(Case(f"wing at zero lift, {defect}, section slope {_slope(a0)}", surface(a0=a0), flight(0.0),
                          lattice(12, 2), polar(5.1), outputs=("CL",), defect=defect))
        aircraft, polars = wing_and_fin(fin_slope)
        cases.append(Case(f"fin at zero sideslip, {defect}, section slope {_slope(fin_slope)}", aircraft, flight(4.0),
                          lattice(7, 3), polars, wrt=("beta",), outputs=("CY", "Cn"), defect=defect))
    return cases


#: Case groups: name -> (function that makes the cases, text of the table, configurations).
GROUPS = {
    "usual": (usual_cases, "Correct copy, usual lattices and lifting lines", tuple(CONFIGS)),
    "stall": (stall_cases, "Correct copy, post-stall states of a wing with 2 and 5 deg of twist",
              ("cpu-float64", "gpu-float32")),
    "sweep": (sweep_cases, "Correct copy, sweep of 75 and 80 deg, 8 chordwise rows", ("cpu-float64", "gpu-float32")),
    "close": (close_cases, "Correct copy, two wings 10 mm and 1 mm apart", ("cpu-float64", "gpu-float32")),
    "ground": (lambda: ground_cases((8,), (0.02, 0.03, 0.05)), "Correct copy, h/c from 0.02 to 0.05, 8 chordwise rows",
               ("cpu-float64", "gpu-float32")),
    "coarse": (lambda: ground_cases((2, 4), (0.02,)), "Correct copy, h/c 0.02, only 2 or 4 chordwise rows",
               ("cpu-float64", "gpu-float32")),
    "shift": (lambda: defect_cases("shift", (5.5, 4.0)),
              "Defect: control-point shift, section slopes 5.5 and 4 per rad", tuple(CONFIGS)),
    "rows": (lambda: defect_cases("rows", (5.5, 4.0)), "Defect: section slope rows, section slopes 5.5 and 4 per rad",
             tuple(CONFIGS)),
    "rows_2pi": (lambda: defect_cases("rows", (TWO_PI,)), "Defect: section slope rows, section slope 2 pi per rad",
                 tuple(CONFIGS)),
    "zero": (zero_cases, "The same defects on a wing at zero lift and on a fin at zero sideslip", tuple(CONFIGS)),
}


# --------------------------------------------------------------------------- measurement
@contextlib.contextmanager
def production(config: str) -> Iterator[None]:
    """Select the device and the GPU precision of the production solve; restore them at the end."""
    device, precision = CONFIGS[config]
    # The setting of the precision can be "auto" (gpu.get_precision() resolves it).
    old = gpu.get_device(), gpu._precision
    try:
        gpu.set_device(device)
        gpu.set_precision(precision)
        yield
    finally:
        gpu.set_device(old[0])
        gpu.set_precision(old[1])


@contextlib.contextmanager
def recorded_errors() -> Iterator[list[tuple[float, float]]]:
    """Record the two backward errors of each gradient call and switch the refusal off."""
    real = viscous._coupling_backward_errors
    seen: list[tuple[float, float]] = []

    def record(*args: Any) -> tuple[float, float]:
        seen.append(real(*args))
        return 0.0, 0.0

    viscous._coupling_backward_errors = record
    try:
        yield seen
    finally:
        viscous._coupling_backward_errors = real


@contextlib.contextmanager
def reference_copy(defect: str | None) -> Iterator[None]:
    """Build the reference copy of the gradient with *defect* (None: the correct copy)."""
    real = adjoint.build_reference

    def build(aircraft: Any, condition: Any, settings: Any, grid: Any, *args: Any, **kwargs: Any) -> Any:
        kwargs.pop("layout", None)
        kwargs["section_rows"] = defect == "rows"
        if defect == "shift":
            grid = dataclasses.replace(grid, fixed_control_points=False)
        return real(aircraft, condition, settings, grid, *args, **kwargs)

    if defect is not None:
        adjoint.build_reference = build
    try:
        yield
    finally:
        adjoint.build_reference = real


def _derivatives(result: Any, case: Case) -> dict[str, dict[str, float]]:
    """Return the scalar derivatives of the outputs (the reference point as three inputs)."""
    out: dict[str, dict[str, float]] = {}
    for name in case.outputs:
        out[name] = {}
        for key in case.wrt:
            value = result.jacobian[name][key]
            if key == "reference":
                out[name].update({f"ref_point[{k}]": float(v) for k, v in enumerate(value["ref_point"])})
            else:
                out[name][key] = float(value)
    return out


def _difference(record: Record, reference: Record) -> float:
    """Return the largest difference of two gradients, relative to the largest derivative of each output [-].

    The value is not a number when the outputs of the two states differ by
    more than 1e-4: the two production solves then returned two branches.
    """
    for name, value in reference.values.items():
        if abs(record.values[name] - value) > 1e-4 * max(abs(value), 0.1):
            return float("nan")
    worst = 0.0
    for name, row in reference.gradient.items():
        scale = max(abs(v) for v in row.values())
        worst = max(worst, *(abs(record.gradient[name][key] - value) / scale for key, value in row.items()))
    return worst


def measure_case(group: str, case: Case, config: str) -> Record:
    """Return the backward errors and the gradient of one case (an error is kept in the record)."""
    record = Record(group=group, label=case.label, config=config)
    state: dict = {}
    real_prepare = viscous._prepare_viscous

    def prepare(*args: Any, **kwargs: Any) -> Any:
        prep, found = real_prepare(*args, **kwargs)
        state.update(found)
        return prep, found

    viscous._prepare_viscous = prepare
    try:
        with production(config), reference_copy(case.defect), recorded_errors() as seen, warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = vt.gradients(case.geometry, case.condition, case.settings, outputs=case.outputs, wrt=case.wrt,
                                  coupling="v1", polars=case.polars, tol=1e-10)
        expected = CONFIGS[config][1]
        if result.precision_primal != expected or (result.device == "cuda") != (CONFIGS[config][0] == "gpu"):
            raise RuntimeError(f"The production solve ran in {result.precision_primal} on {result.device}, not in {config}.")
        record.state, record.response = seen[-1]
        record.values = {name: float(result.values[name]) for name in case.outputs}
        record.gradient = _derivatives(result, case)
        record.outside = int(np.sum(state["outside"]))
        record.post_stall = int(np.sum(state["post_stall"]))
    except GradientScopeError as exc:
        # A coupling that does not converge has no gradient. The table leaves such a case out.
        record.error = str(exc)
    finally:
        viscous._prepare_viscous = real_prepare
    return record


def measure(groups: Sequence[str], configs: Sequence[str], progress: bool = True) -> list[Record]:
    """Measure the cases of *groups* in *configs*; return the records.

    Parameters
    ----------
    groups : sequence of str
        Names from :data:`GROUPS`.
    configs : sequence of str
        Names from :data:`CONFIGS`. A group uses only its own configurations.
    progress : bool, optional
        Print one line for each group and configuration (default True).

    Returns
    -------
    list of Record
        One record for each case and configuration.
    """
    records: list[Record] = []
    for group in groups:
        make, _, wanted = GROUPS[group]
        reference: dict[str, Record] = {}
        for config in (c for c in CONFIGS if c in configs and c in wanted):
            start = time.perf_counter()
            found = []
            for case in make():
                record = measure_case(group, case, config)
                if record.error is None and case.defect is None:
                    if config == "cpu-float64":
                        reference[case.label] = record
                    elif case.label in reference:
                        record.difference = _difference(record, reference[case.label])
                elif record.error is None:
                    correct = measure_case(group, dataclasses.replace(case, defect=None), config)
                    record.difference = _difference(record, correct)
                found.append(record)
            records += found
            if progress:
                kept = accepted(found)
                values = f"{min(r.omega for r in kept):.1e} to {max(r.omega for r in kept):.1e}" if kept else "-"
                print(f"{group} {config}: {len(kept)} of {len(found)} states, omega {values} "
                      f"({time.perf_counter() - start:.0f} s)", flush=True)
    return records


def accepted(records: Sequence[Record]) -> list[Record]:
    """Return the records that the table counts.

    These are the converged states. The ``stall`` group also needs post-stall
    strips, and each strip inside its polar table.
    """
    return [r for r in records if r.error is None
            and (r.group != "stall" or (r.post_stall > 0 and r.outside == 0))]


# --------------------------------------------------------------------------- text
def _number(value: float) -> str:
    """Return a value with two digits, for example "1.3e-5", or 0."""
    return "0" if value == 0.0 else re.sub(r"e([+-])0(\d)$", r"e\1\2", f"{value:.1e}")


def _limit(value: float) -> str:
    """Return a limit of the code as text, for example "2e-5"."""
    return re.sub(r"e([+-])0(\d)$", r"e\1\2", f"{value:g}")


def _span(values: Sequence[float]) -> str:
    """Return the range of *values* as text."""
    low, high = min(values), max(values)
    return _number(low) if low == high else f"{_number(low)} to {_number(high)}"


def table(records: Sequence[Record]) -> str:
    """Return the Markdown table of the records, one row for each group and configuration."""
    lines = [
        "| Reference copy and cases | Production solve | States | `omega` | `omega_e` | Largest difference of the gradient |",
        "| --- | --- | ---: | --- | --- | --- |",
    ]
    for group, (_, text, _) in GROUPS.items():
        for config in CONFIGS:
            rows = accepted([r for r in records if r.group == group and r.config == config])
            if not rows:
                continue
            device, precision = CONFIGS[config]
            differences = [r.difference for r in rows if np.isfinite(r.difference)]
            lines.append(f"| {text} | {precision}, {device.upper()} | {len(rows)} | {_span([r.state for r in rows])} "
                         f"| {_span([r.response for r in rows])} | {_number(max(differences)) if differences else 'reference'} |")
    return "\n".join(lines)


def _separated(correct: Sequence[Record], defects: Sequence[Record], limit: float) -> tuple[Record, Record]:
    """Return the largest correct record and the smallest defect; stop when *limit* is not between them."""
    largest, smallest = max(correct, key=lambda r: r.omega), min(defects, key=lambda r: r.omega)
    finite = all(np.isfinite(r.omega) for r in (*correct, *defects))
    if not finite or not largest.omega < limit < smallest.omega:
        raise RuntimeError(
            f"The limit {limit:g} does not separate the correct states (largest {largest.omega:.3g}: {largest.label}, "
            f"{largest.config}) from the defects (smallest {smallest.omega:.3g}: {smallest.label}, {smallest.config}).")
    return largest, smallest


def limit_text(records: Sequence[Record]) -> str:
    """Return the text on the two limits of the code, with the measured values (Markdown).

    Raises
    ------
    RuntimeError
        When a limit does not separate the measured correct states from the
        measured defects. The text would not be true.
    """
    single = [r for r in accepted(records) if r.config == "gpu-float32"]
    double = [r for r in accepted(records) if r.config != "gpu-float32"]
    limit = viscous._residual_limit("float32")
    largest, smallest = _separated([r for r in single if r.group in ACCEPTED],
                                   [r for r in single if r.group in REFUSED], limit)
    coarse = [r for r in single if r.group == "coarse"]
    above = sum(r.omega > limit for r in coarse)
    text = (
        f"* float32: the largest value of a correct state is {_number(largest.omega)} ({largest.label}), without the "
        f"meshes of 2 or 4 chordwise rows at h/c 0.02. The smallest value of a defect is {_number(smallest.omega)} "
        f"({smallest.label}). The limit of {_limit(limit)} is between them. With only 2 or 4 chordwise rows at h/c 0.02, "
        f"the largest value of a correct state is {_number(max(r.omega for r in coarse))}, and {above} of "
        f"{len(coarse)} states are above the limit.")
    if above:
        text += (" The call refuses these states. Use more chordwise rows at such a height, or repeat the call in "
                 "float64.")
    limit = viscous._residual_limit("float64")
    largest, smallest = _separated([r for r in double if r.group not in REFUSED],
                                   [r for r in double if r.group in REFUSED], limit)
    return text + (
        f"\n* float64: the largest value of a correct state is {_number(largest.omega)} ({largest.label}), and the "
        f"smallest value of a defect is {_number(smallest.omega)} ({smallest.label}). The limit of {_limit(limit)} is "
        "between them.")


def include_text(records: Sequence[Record], day: str) -> str:
    """Return the text of the include file of the theory manual."""
    parts = {
        "v1-backward-error-table": f"Measured on {day}:\n\n{table(records)}",
        "v1-backward-error-limits": limit_text(records),
    }
    blocks = ["<!-- Generated by validation/v1_backward_error.py. -->"]
    blocks += [f"<!-- {key}:start -->\n{body}\n<!-- {key}:end -->" for key, body in parts.items()]
    return "\n\n".join(blocks) + "\n"


# --------------------------------------------------------------------------- command line
def _names(text: str, allowed: Sequence[str]) -> tuple[str, ...]:
    """Return the comma-separated names of *text*; refuse a name outside *allowed*."""
    names = tuple(s.strip() for s in text.split(",") if s.strip())
    bad = [n for n in names if n not in allowed]
    if bad or not names:
        raise argparse.ArgumentTypeError(f"unknown {bad}; use names from {list(allowed)}.")
    return names


def main(argv: Sequence[str] | None = None) -> int:
    """Run the measurement; return 0, or 1 when the include file cannot be written."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n", 1)[0])
    parser.add_argument("--groups", type=lambda s: _names(s, tuple(GROUPS)), default=tuple(GROUPS),
                        help="Comma-separated case groups (default: all).")
    parser.add_argument("--configs", type=lambda s: _names(s, tuple(CONFIGS)), default=tuple(CONFIGS),
                        help="Comma-separated production configurations (default: all).")
    parser.add_argument("--write", action="store_true", help="Write docs/_v1_backward_error.inc (needs a GPU).")
    parser.add_argument("--json", default=None, help="Write every record to this JSON file.")
    args = parser.parse_args(argv)
    configs = args.configs
    if not gpu.available():
        configs = tuple(c for c in configs if c.startswith("cpu"))
        print(f"The GPU pipelines cannot run ({gpu.unavailable_reason()}): the GPU configurations are skipped.")
    complete = set(args.groups) == set(GROUPS) and set(configs) == set(CONFIGS)
    if args.write and not complete:
        print("--write needs all case groups and all production configurations. Nothing is measured.")
        return 1
    print(f"ventorum {vt.__version__}: {Path(vt.__file__).resolve()}", flush=True)
    records = measure(args.groups, configs)
    print()
    print(table(records))
    if complete:
        print()
        print(limit_text(records))
    if args.json is not None:
        Path(args.json).write_text(json.dumps([dataclasses.asdict(r) for r in records], indent=1), encoding="utf-8")
    if args.write:
        INCLUDE.write_text(include_text(records, date.today().isoformat()), encoding="utf-8", newline="\n")
        print(f"Wrote {INCLUDE.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
