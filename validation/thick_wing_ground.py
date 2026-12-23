# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Measure where the section thickness changes the lift of a wing near the ground.

Run from the repository root::

    python validation/thick_wing_ground.py

The thick-wing ground rule of the trust score (``ventorum.core._thick_wing``)
needs a measure of "low lift". This script finds it with the two solvers. The
vortex lattice (``solver_type="vlm"``) models the wing as a sheet without
thickness. The 3D panel method (``solver_type="panel3d"``) includes the
section thickness.

Definitions
-----------
* Same position: both solvers have the same geometry, angle of attack and
  height of the reference point. The height of a case is the clearance ratio
  ``h_min/c_max`` of the lattice sheet [-]. The skin of the thick wing can be
  lower than the sheet, so the ratio of the panel method can be smaller.
* Ground gain: the CL near the ground minus the CL in free air, with one
  solver and one mesh. The free-air difference of the two solvers (their lift
  slopes) is thus not in the comparison.
* Thickness effect: the ground gain of the lattice minus the ground gain of
  the 3D panel method [-]. The table gives it in per cent of the lift of the
  result.
* Measured limit: the largest lift coefficient of a solver at which the
  thickness effect is :data:`LEVEL` of the lift. It is the linear
  interpolation between two angles of attack.
* Band: ``uncertainty_CL`` of the trust score [-]. For a result with the rule
  it is not smaller than an estimate of the thickness effect
  (``ventorum.core._thick_wing.thickness_effect``). :func:`check` compares it
  with the measured effect.

Both solvers are inviscid. The script compares two models. It does not compare
a model with a measurement. In a wind-tunnel test of thick wings the measured
lift is between the two results (Kjelgaard and Paulson, NASA TM-80199, 1981;
Paulson and Kjelgaard, NASA TP-2068, 1982). Where this is true, the effect is
an upper bound of the error that the thickness causes in each solver.

The rectangular wings of :data:`AR_VALUES` and :data:`SHAPES` give the table.
The wings of :data:`OTHER_WINGS` check that the limit also describes sweep,
taper, dihedral, twist, camber and flaps. :func:`check` compares the rule of
the solver results with the measured effect of each case. The rule of the 3D
panel method has a higher height limit than the rule of the vortex lattice.
The last height of :data:`GAPS` is above both limits. It shows the effect that
the rule leaves out.
"""

from __future__ import annotations

import contextlib
import math
import warnings

import numpy as np

import ventorum as vt
from ventorum.core import _thick_wing as rule
from ventorum.solvers.factory import make_solver

#: Aspect ratios [-] and NACA sections of the rectangular wings.
AR_VALUES = (2.0, 6.0, 10.0)
SHAPES = ("0006", "0012", "0018")
#: Clearance ratios h_min/c_max of the lattice sheet [-].
GAPS = (0.12, 0.2, 0.3, 0.44, 0.6, 0.69, 0.8)
#: Angles of attack [deg], in increasing order.
ALPHAS_DEG = (-6.0, -2.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0)
#: Thickness effect that sets the measured limit, as a fraction of the lift [-].
LEVEL = rule.LEVEL
#: Smallest part of the cases with the rule whose band covers the effect [-].
COVERAGE = 0.95
#: Free-stream speed [m/s].
V_INF = 30.0
#: Meshes: spanwise panels per semi-span and chordwise panels [-]. A slow test
#: compares the measured limit with that of a mesh of 24 x 48 panels.
MESHES = {"vlm": (12, 16), "panel3d": (8, 16)}
SOLVERS = tuple(MESHES)
#: Wings of other shapes: the keyword arguments of :func:`make_wing`.
OTHER_WINGS = {
    "sweep 30 deg, AR 4": dict(ar=4.0, sweep_deg=30.0),
    "sweep 45 deg, AR 4": dict(ar=4.0, sweep_deg=45.0),
    "sweep 45 deg, AR 2, NACA 0015": dict(ar=2.0, sweep_deg=45.0, shape="0015"),
    "taper 0.5": dict(taper=0.5),
    "taper 0.5, NACA 0018": dict(taper=0.5, shape="0018"),
    "dihedral 5 deg": dict(dihedral_deg=5.0),
    "dihedral -5 deg": dict(dihedral_deg=-5.0),
    "washout 3 deg": dict(washout_deg=3.0),
    "NACA 4412": dict(shape="4412"),
    "NACA 23015": dict(shape="23015"),
    "NACA 6409": dict(shape="6409"),
    "flap 10 deg": dict(flap_deg=10.0),
    "flap 20 deg, NACA 0018": dict(flap_deg=20.0, shape="0018"),
}


@contextlib.contextmanager
def _cpu_device():
    """Run the block on the CPU without the run-time warnings and restore the device setting after it."""
    previous = vt.gpu.get_device()
    vt.gpu.set_device("cpu")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            yield
    finally:
        vt.gpu.set_device(previous)


def make_wing(ar: float = 6.0, shape: str = "0012", taper: float = 1.0, sweep_deg: float = 0.0,
              dihedral_deg: float = 0.0, washout_deg: float = 0.0, flap_deg: float = 0.0) -> vt.Aircraft:
    """Return a wing with a mean chord of 1 m.

    Parameters
    ----------
    ar : float, optional
        Aspect ratio of the flat wing [-].
    shape : str, optional
        NACA designation of the section.
    taper : float, optional
        Tip chord divided by the root chord [-].
    sweep_deg, dihedral_deg, washout_deg : float, optional
        Leading-edge sweep, dihedral and twist from the root to the tip
        (positive nose down) [deg].
    flap_deg : float, optional
        Deflection of a full-span flap with the hinge at 75 % chord [deg],
        positive down.

    Returns
    -------
    vt.Aircraft
        Aircraft with one wing and the computed reference values.
    """
    root = 2.0 / (1.0 + taper)
    controls = [vt.ControlSurface(name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75,
                                  deflection=math.radians(flap_deg))] if flap_deg else []
    wing = vt.LiftingSurface(
        name="Wing", semi_span=0.5 * ar, sweep_le=math.radians(sweep_deg), dihedral=math.radians(dihedral_deg),
        controls=controls,
        sections=[vt.WingSection(y_frac=0.0, chord=root, shape=shape),
                  vt.WingSection(y_frac=1.0, chord=root * taper, shape=shape, twist=-math.radians(washout_deg))],
    )
    aircraft = vt.Aircraft(surfaces=[wing])
    aircraft.compute_reference_values()
    return aircraft


def _solve(aircraft: vt.Aircraft, solver: str, conditions: list[vt.FlightCondition]) -> list[vt.SolverResult]:
    """Solve all *conditions* of one wing with one solver on its mesh of :data:`MESHES`."""
    n_panels, n_chord = MESHES[solver]
    settings = vt.SolverSettings(solver_type=solver, n_panels=n_panels, n_chord=n_chord,
                                 panel_backend="numba" if solver == "panel3d" else "auto")
    engine = make_solver(solver)
    if solver == "panel3d":
        return engine.solve(aircraft, conditions, settings)
    lattice = engine.build(aircraft, settings, conditions[0])
    return engine.solve_batch(lattice, conditions, settings, aircraft.S_ref, aircraft.b_ref, aircraft.c_ref)


def measure_wing(gaps: tuple[float, ...] = GAPS, alphas_deg: tuple[float, ...] = ALPHAS_DEG, **wing) -> dict:
    """Measure the thickness effect of one wing at all heights and angles of attack.

    Parameters
    ----------
    gaps : tuple of float, optional
        Clearance ratios h_min/c_max of the lattice sheet [-].
    alphas_deg : tuple of float, optional
        Angles of attack [deg].
    **wing
        The keyword arguments of :func:`make_wing`.

    Returns
    -------
    dict
        ``wing`` (the data of the rule for this wing, or None for a thin
        wing), ``effect`` (the thickness effect [-]) and one dictionary per
        solver: ``CL``, ``h_over_c`` and ``band`` (the band
        ``uncertainty_CL`` of the trust score) [-], and ``on`` (True where the
        result has the rule). Each array has one row per height and one column
        per angle.
    """
    aircraft = make_wing(**wing)
    alphas = np.radians(alphas_deg)
    c_max = max(section.chord for section in aircraft.surfaces[0].sections)
    free = [vt.FlightCondition(V_inf=V_INF, alpha=float(a)) for a in alphas]
    with _cpu_device():
        # The clearance of the sheet is linear in the reference height: h_min = h - offset.
        probe = 10.0 * c_max
        high = _solve(aircraft, "vlm", [vt.FlightCondition(V_inf=V_INF, alpha=float(a), h=probe) for a in alphas])
        offset = [probe - result.details["h_min"] for result in high]
        near = [vt.FlightCondition(V_inf=V_INF, alpha=float(a), h=gap * c_max + off)
                for gap in gaps for a, off in zip(alphas, offset)]
        data, gain = {"wing": rule.main_wing(aircraft)}, {}
        for solver in SOLVERS:
            results = _solve(aircraft, solver, free + near)
            lift = np.array([r.totals.CL for r in results]).reshape(len(gaps) + 1, -1)
            gain[solver] = lift[1:] - lift[0]
            trusts = [r.totals.trust for r in results[len(free):]]
            data[solver] = {
                "CL": lift[1:],
                "h_over_c": np.array([r.details["h_min"] / c_max for r in results[len(free):]]).reshape(lift[1:].shape),
                "on": np.array(["thick_wing_ground" in t.factors for t in trusts]).reshape(lift[1:].shape),
                "band": np.array([t.uncertainty_CL for t in trusts]).reshape(lift[1:].shape),
            }
    data["effect"] = gain["vlm"] - gain["panel3d"]
    return data


def measured_limit(data: dict, solver: str) -> np.ndarray:
    """Return the largest CL [-] of *solver* with an effect of :data:`LEVEL` of the lift, one value per height.

    The value is the linear interpolation between two angles. NaN: the effect
    is below the level at all angles or above it at the largest angle.
    """
    limits = []
    for lift, effect in zip(data[solver]["CL"], data["effect"]):
        excess = effect - LEVEL * np.abs(lift)
        above = np.flatnonzero(excess >= 0.0)
        if not above.size or above[-1] == len(lift) - 1:
            limits.append(math.nan)
            continue
        i = above[-1]
        limits.append(float(lift[i] + (lift[i + 1] - lift[i]) * excess[i] / (excess[i] - excess[i + 1])))
    return np.array(limits)


def rule_limit(data: dict, solver: str) -> np.ndarray:
    """Return the lift limit [-] of the rule at each height for a wing without sweep, dihedral, twist or camber.

    The mean clearance of the sheet is then its smallest clearance. For the
    panel method the value uses the clearance of the skin at the angle of the
    measured limit.
    """
    lift, height = data[solver]["CL"], data[solver]["h_over_c"]
    at_limit = [np.interp(value, row, h) if math.isfinite(value) else math.nan
                for value, row, h in zip(measured_limit(data, solver), lift, height)]
    return data["wing"]["lift"] * np.log(1.0 / np.array(at_limit))


def measure() -> dict:
    """Return the output of :func:`measure_wing` for all wings, with the wing name as the key."""
    wings = {f"AR {ar:g}, NACA {shape}": dict(ar=ar, shape=shape) for ar in AR_VALUES for shape in SHAPES}
    return {name: measure_wing(**wing) for name, wing in {**wings, **OTHER_WINGS}.items()}


def cases(data: dict) -> dict[str, np.ndarray]:
    """Return all cases of each solver below the height limit of its rule as flat arrays.

    ``share`` is the thickness effect divided by the absolute lift [-],
    ``CL`` the lift coefficient [-], ``on`` True where the result has the
    rule, ``beyond`` True where the effect is larger than the band
    ``uncertainty_CL`` of the trust score and ``high`` True above the height
    limit of the vortex lattice, where only the 3D panel method has the rule.
    ``ratio`` is the band divided by the effect [-], infinite without a
    positive effect.
    """
    out = {"share": [], "CL": [], "on": [], "beyond": [], "high": [], "ratio": []}
    for wing in data.values():
        for solver in SOLVERS:
            low = wing[solver]["h_over_c"] < rule.HEIGHTS[solver][0]
            out["high"].append(wing[solver]["h_over_c"][low] >= rule.HEIGHTS["vlm"][0])
            lift = wing[solver]["CL"][low]
            out["share"].append(wing["effect"][low] / np.maximum(np.abs(lift), 1e-6))
            out["CL"].append(lift)
            out["on"].append(wing[solver]["on"][low])
            effect, band = wing["effect"][low], wing[solver]["band"][low]
            out["beyond"].append(effect > band)
            out["ratio"].append(np.divide(band, effect, out=np.full(band.shape, math.inf), where=effect > 0.0))
    return {key: np.concatenate(values) for key, values in out.items()}


def summary(data: dict) -> dict[str, float]:
    """Return the numbers of the documentation from the cases of :func:`measure`.

    ``wings`` and ``n`` are the numbers of wings and of cases below the
    height limits of the rule. ``missed`` is the largest effect [%] without
    the rule and ``missed_high`` the same above the height limit of the vortex
    lattice. ``negative`` and ``negative_high`` are the smallest effects [%]
    at a negative lift, below and above that limit. ``early`` [%] is the part of the cases with the rule and a
    positive lift whose effect is below :data:`LEVEL`. ``beyond`` [%] is the
    part of the cases with the rule whose effect is larger than the band
    ``uncertainty_CL`` of the trust score, and ``ratio`` the median of the
    band divided by the effect [-] in the cases with the rule.
    """
    flat = cases(data)
    share, lift, on, high = 100.0 * flat["share"], flat["CL"], flat["on"], flat["high"]
    early = share[on & (lift > 0.0)] < 100.0 * LEVEL
    return {"wings": len(data), "n": int(share.size), "missed": float(share[~on].max(initial=0.0)),
            "missed_high": float(share[~on & high].max(initial=0.0)),
            "negative": float(share[(lift < 0.0) & ~high].min(initial=math.inf)),
            "negative_high": float(share[(lift < 0.0) & high].min(initial=math.inf)),
            "early": 100.0 * float(np.mean(early)), "beyond": 100.0 * float(np.mean(flat["beyond"][on])),
            "ratio": float(np.median(flat["ratio"][on]))}


def check(data: dict) -> None:
    """Check that the rule of the solver results describes the measured effect.

    Without the rule, the effect must be below 1.5 times :data:`LEVEL`. Each
    case with a negative lift must have the rule. The band of the trust score
    must cover the effect in at least :data:`COVERAGE` of the cases with the
    rule. A measurement that does not show this raises ``RuntimeError``.
    """
    flat, numbers = cases(data), summary(data)
    if numbers["missed"] > 150.0 * LEVEL:
        raise RuntimeError(f"A result without the rule has a thickness effect of {numbers['missed']:.1f} % of its lift.")
    if not np.all(flat["on"][flat["CL"] <= 0.0]):
        raise RuntimeError("A result with a zero or negative lift does not have the rule.")
    if numbers["beyond"] > 100.0 * (1.0 - COVERAGE):
        raise RuntimeError(f"The band uncertainty_CL is smaller than the thickness effect in {numbers['beyond']:.1f} % of "
                           f"the cases with the rule. The limit is {100.0 * (1.0 - COVERAGE):.0f} %.")


def _columns() -> list[tuple[float, str]]:
    """Return the heights of the table [-] and the solver whose rule the table gives there."""
    return [(gap, "vlm" if gap < rule.HEIGHTS["vlm"][0] else "panel3d") for gap in GAPS
            if gap < rule.HEIGHTS["panel3d"][0]]


def table(data: dict) -> str:
    """Return the limits of the rectangular wings as a Markdown table.

    Each cell has the measured limits of the vortex lattice and of the 3D
    panel method. The limit of the rule is in parentheses: for the lattice
    sheet, and above its height limit for the 3D panel method.
    """
    columns = _columns()
    lines = ["| Aspect ratio | t/c | " + " | ".join(f"h/c = {gap:g}" for gap, _ in columns) + " |",
             "| ---: | ---: |" + " ---: |" * len(columns)]
    for ar in AR_VALUES:
        for shape in SHAPES:
            entry = data[f"AR {ar:g}, NACA {shape}"]
            limits = {solver: rule_limit(entry, solver) for solver in SOLVERS}
            cells = [f"{lattice:.2f}, {panel:.2f} ({limits[solver][i]:.2f})" for i, ((_, solver), lattice, panel) in
                     enumerate(zip(columns, measured_limit(entry, "vlm"), measured_limit(entry, "panel3d")))]
            lines.append(f"| {ar:g} | {int(shape[2:]) / 100:.2f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def text(data: dict) -> str:
    """Return the table and the sentences of the manual (Markdown). A failed :func:`check` raises ``RuntimeError``."""
    check(data)
    numbers = summary(data)
    (lattice, _), (panels, _) = rule.HEIGHTS["vlm"], rule.HEIGHTS["panel3d"]
    wings = [entry for name, entry in data.items() if name.startswith("AR ")]
    last = [value for entry in wings for solver in SOLVERS for value in measured_limit(entry, solver)[-1:]]
    above = [i for i, (_, solver) in enumerate(_columns()) if solver == "panel3d"]
    ratio = np.array([100.0 * measured_limit(entry, "panel3d")[above] / rule_limit(entry, "panel3d")[above]
                      for entry in wings])
    return (
        f"{table(data)}\n\n"
        f"Each cell gives the measured limits of the vortex lattice and of the 3D panel method. The limit of the rule "
        f"is in parentheses. Above h/c = {lattice:g} it is the limit of the 3D panel method, because the rule of the "
        f"vortex lattice stops there. The rule was checked on {numbers['wings']} wings: the wings of the table and "
        "wings with sweep, taper, dihedral, twist, camber and flaps. "
        f"There are {numbers['n']} cases of both solvers below their height limits. "
        f"Without the rule, the thickness effect is at most {numbers['missed']:.1f} % of the lift. "
        f"Of the cases with the rule and a positive lift, {numbers['early']:.0f} % have an effect below "
        f"{100 * LEVEL:g} %. The band `uncertainty_CL` covers the effect in {100.0 - numbers['beyond']:.1f} % of the "
        f"cases with the rule. The median of the band is {numbers['ratio']:.1f} times the effect.\n\n"
        f"The limit of the lift coefficient falls with the height. It is zero when the mean clearance is one mean "
        f"chord. At the heights of the table above h/c = {lattice:g}, the measured limit of the 3D panel method is "
        f"{ratio.min():.0f} % to {ratio.max():.0f} % of the limit of the rule. The rule thus starts at a higher lift "
        "than necessary on thin wings with a low aspect ratio. On all wings of the check, the effect without the rule "
        f"is at most {numbers['missed_high']:.1f} % of the lift at these heights. At a negative lift the effect is at least "
        f"{numbers['negative']:.1f} % of the lift below h/c = {lattice:g}, and at least "
        f"{numbers['negative_high']:.1f} % at the heights above it. At h/c = {GAPS[-1]:g} the effect is still "
        f"{100 * LEVEL:g} % of the lift at a lift coefficient of {min(last):.2f} to {max(last):.2f} on the wings of the "
        f"table. No rule applies at h/c = {panels:g} or more."
    )


def main() -> None:
    """Measure all wings, print the table of the documentation and the cases of the other wings."""
    print(f"ventorum: {vt.__file__}")
    print(f"Meshes (spanwise panels per semi-span, chordwise panels): {MESHES}. CPU, float64.")
    print(f"Measured limit: CL with a thickness effect of {100 * LEVEL:g} % of the lift.")
    print()
    data = measure()
    print("| Wing | Solver | " + " | ".join(f"h/c = {gap:g}" for gap in GAPS)
          + " | Largest effect without the rule below its height limit [%] |")
    print("| --- | --- |" + " ---: |" * (len(GAPS) + 1))
    for name, entry in data.items():
        for solver in SOLVERS:
            low = entry[solver]["h_over_c"] < rule.HEIGHTS[solver][0]
            share = 100.0 * entry["effect"] / np.maximum(np.abs(entry[solver]["CL"]), 1e-6)
            off = share[low & ~entry[solver]["on"]]
            print(f"| {name} | {solver} | " + " | ".join(f"{v:.3f}" for v in measured_limit(entry, solver))
                  + f" | {off.max() if off.size else math.nan:+.1f} |")
    print()
    print("### Text of the documentation")
    print()
    print(text(data))


if __name__ == "__main__":
    main()
