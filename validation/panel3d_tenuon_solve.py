"""Measure the agreement of the mixed-precision Tenuon solve of the 3D panel method.

Run from the repository root on a machine with a CUDA build of Tenuon::

    python validation/panel3d_tenuon_solve.py

The script solves one wing in float64 on the GPU and on the CPU with the
numpy reference kernels, in free air and in ground effect. On the GPU it
uses the Tenuon kernels with the mixed-precision ``DenseLU`` (a float32
factor with iterative refinement in float64) and, for comparison, the
default kernels with the PyTorch float64 LU. It prints the relative
differences of CL, CDi and Cm. ``validation/document_numbers.py`` writes the
sentence of the user guides from this measurement. The numbers are computed
on each run; none are typed here. They depend on the GPU, and they change a
little from run to run, because the GPU adds in another order each time.
"""

from __future__ import annotations

import contextlib
import math
import os
import tempfile

import ventorum as vt
from ventorum import gpu
from ventorum.hardware import profile

#: Heights of the moment reference point above the ground [m]; None is free air.
HEIGHTS_M = (None, 0.5)
#: Panels of the case: spanwise per semi-span and chordwise per surface.
PANELS = (16, 12)
#: Angle of attack [deg] and speed [m/s] of the case.
ALPHA_DEG = 4.0
SPEED = 30.0


def unavailable_reason() -> str | None:
    """Return why the Tenuon GPU kernels cannot run on this machine, or None if they can."""
    if not gpu.available():
        return gpu.unavailable_reason()
    ok, reason = gpu.tenuon_available()
    return None if ok else reason


def _wing() -> vt.Aircraft:
    """Return the tapered NACA 0012 wing of the case [m]."""
    wing = vt.LiftingSurface(name="Wing", semi_span=1.5, sections=[
        vt.WingSection(0.0, 1.0, shape="0012"), vt.WingSection(1.0, 0.7, shape="0012")])
    return vt.Aircraft(name="TenuonSolve", surfaces=[wing])


@contextlib.contextmanager
def _own_configuration():
    """Use an empty configuration folder: no profile applies, and the parity record of the user stays as it is."""
    old_dir = os.environ.get("VENTORUM_CONFIG_DIR")
    old = gpu.get_kernel_backend(), gpu._precision
    with tempfile.TemporaryDirectory(prefix="ventorum_tenuon_solve_") as folder:
        os.environ["VENTORUM_CONFIG_DIR"] = folder
        profile.reset_profile_cache()
        try:
            gpu.set_precision("float64")
            yield
        finally:
            gpu._kernels = old[0]
            gpu.set_precision(old[1])
            if old_dir is None:
                os.environ.pop("VENTORUM_CONFIG_DIR", None)
            else:
                os.environ["VENTORUM_CONFIG_DIR"] = old_dir
            profile.reset_profile_cache()


def _difference(value: float, reference: float) -> float:
    """Return the relative difference [-] of *value* from *reference*."""
    return abs(value - reference) / abs(reference)


def measure(kernels: str = "tenuon") -> list[dict]:
    """Return one row per height with the relative differences [-] from the CPU numpy reference.

    Parameters
    ----------
    kernels : str, optional
        GPU kernel backend: ``"tenuon"`` (default, a manual selection that
        runs the parity check first) or ``"auto"``.
    """
    rows = []
    aircraft = _wing()
    n_span, n_chord = PANELS
    options = dict(solver_type="panel3d", n_panels=n_span, n_chord=n_chord, panel_cache=False)
    with _own_configuration():
        gpu.set_kernel_backend(kernels)
        for height in HEIGHTS_M:
            condition = vt.FlightCondition(V_inf=SPEED, alpha=math.radians(ALPHA_DEG), h=height)
            reference = vt.analyze(aircraft, condition, vt.SolverSettings(panel_backend="numpy", **options)).totals
            result = vt.analyze(aircraft, condition, vt.SolverSettings(panel_backend="gpu", **options))
            backends = result.details["dispatch"]["backends"]
            rows.append({
                "height_m": height,
                "unknowns": len(result.details["mesh"].panels),
                "solver": backends["solve"],
                "refinement_steps": backends.get("refinement_steps"),
                "refinement_fallback": backends.get("refinement_fallback"),
                **{name: _difference(getattr(result.totals, name), getattr(reference, name))
                   for name in ("CL", "CDi", "Cm")},
            })
    return rows


def main() -> int:
    """Print the two measurements as a table."""
    reason = unavailable_reason()
    if reason is not None:
        print(f"The Tenuon GPU kernels cannot run on this machine: {reason}")
        return 1
    print("| dense solver | height [m] | unknowns | refinement steps | CL | CDi | Cm |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for kernels in ("tenuon", "auto"):
        for row in measure(kernels):
            height = "free air" if row["height_m"] is None else f"{row['height_m']:g}"
            steps = "none" if row["refinement_steps"] is None else row["refinement_steps"]
            print(f"| {row['solver']} | {height} | {row['unknowns']} | {steps} | "
                  + " | ".join(f"{row[name]:.2e}" for name in ("CL", "CDi", "Cm")) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
