"""Measure the difference between the float32 results of the GPU and the float64 results of the CPU.

Run from the repository root on a machine with a GPU that the pipelines can use::

    python validation/gpu_float32_difference.py

The script solves a wing with a tail with the vortex lattice and with the
linear and nonlinear lifting lines, in free air and in ground effect, on the
GPU in float32 and on the CPU in float64. The group ``small`` holds one
angle on a small lattice; the group ``large`` holds one angle on a larger
lattice and a sweep. It prints the relative differences of CL, CDi and Cm.
``validation/document_numbers.py`` writes the sentence of the GPU guide from
this measurement. The numbers are computed on each run; none are typed here.
They depend on the GPU and its kernels.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
import warnings

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.hardware import profile

#: Coefficients of the comparison [-].
COEFFICIENTS = ("CL", "CDi", "Cm")
#: Relative tolerance [-] of the float32 parity tests of the GPU (``TOL["float32"]`` of the GPU test files).
TEST_TOLERANCE = 2.0e-5
#: Speed [m/s], and the height of the moment reference point above the ground [m] of the ground cases.
SPEED = 30.0
HEIGHT_M = 2.0
#: The mesh of each group (panels per semi-span and surface, chordwise panels of the vortex lattice) and its angles [deg].
GROUPS = {
    "small": {"mesh": (8, 4), "angles": ((4.0,),)},
    "large": {"mesh": (40, 8), "angles": ((4.0,), tuple(np.linspace(-2.0, 12.0, 8)))},
}
SOLVERS = {"vlm": vt.VortexLatticeSolver, "linear": vt.LinearLLTSolver, "nonlinear": vt.NonlinearLLTSolver}


def unavailable_reason() -> str | None:
    """Return why the GPU pipelines cannot run on this machine, or None if they can."""
    return None if gpu.available() else gpu.unavailable_reason()


def _aircraft() -> vt.Aircraft:
    """Return the tapered wing with a tail of the cases [m]."""
    wing = vt.LiftingSurface(name="Wing", semi_span=5.0, sweep_le=np.radians(5.0), sections=[
        vt.WingSection(0.0, 1.4), vt.WingSection(1.0, 0.8, twist=np.radians(-2.0))])
    tail = vt.LiftingSurface(name="Tail", semi_span=1.6, position=np.array([4.0, 0.0, 0.5]), sections=[
        vt.WingSection(0.0, 0.7), vt.WingSection(1.0, 0.5)])
    return vt.Aircraft(name="Float32", surfaces=[wing, tail])


@contextlib.contextmanager
def _own_settings():
    """Use the default kernels without a machine profile, and give back the settings of the user."""
    old = gpu._device, gpu._precision, gpu._kernels
    old_dir = os.environ.get("VENTORUM_CONFIG_DIR")
    with tempfile.TemporaryDirectory(prefix="ventorum_float32_") as folder:
        os.environ["VENTORUM_CONFIG_DIR"] = folder
        profile.reset_profile_cache()
        try:
            gpu._kernels = "auto"
            yield
        finally:
            gpu._device, gpu._precision, gpu._kernels = old
            if old_dir is None:
                os.environ.pop("VENTORUM_CONFIG_DIR", None)
            else:
                os.environ["VENTORUM_CONFIG_DIR"] = old_dir
            profile.reset_profile_cache()


def _coefficients(name: str, device: str, precision: str, mesh, angles, height) -> tuple[np.ndarray, int]:
    """Return the coefficients (angles, 3) of a solve on *device* and the number of panels of its lattice."""
    gpu.set_device(device)
    gpu.set_precision(precision)
    settings = vt.SolverSettings(solver_type=name, n_panels=mesh[0], n_chord=mesh[1])
    results = SOLVERS[name]().solve_sweep(_aircraft(), vt.FlightCondition(V_inf=SPEED, h=height), settings, np.radians(angles))
    if any(result.details["dispatch"]["device"] != device for result in results):
        raise RuntimeError(f"The {name} case did not run on the device {device!r}.")
    return (np.array([[getattr(result.totals, key) for key in COEFFICIENTS] for result in results]),
            np.size(results[0].details["gamma"]))


def measure() -> list[dict]:
    """Return one row per case with the relative differences [-] of the coefficients.

    The difference of a coefficient is the largest absolute difference over
    the angles of the case, divided by the largest absolute float64 value of
    this coefficient over these angles.
    """
    rows = []
    with _own_settings(), warnings.catch_warnings():
        warnings.simplefilter("ignore")  # The notes of the lifting lines on the ground and on their section points.
        for group, data in GROUPS.items():
            for name in SOLVERS:
                for height in (None, HEIGHT_M):
                    for angles in data["angles"]:
                        reference, panels = _coefficients(name, "cpu", "float64", data["mesh"], angles, height)
                        values, _ = _coefficients(name, "gpu", "float32", data["mesh"], angles, height)
                        difference = np.max(np.abs(values - reference), axis=0) / np.max(np.abs(reference), axis=0)
                        rows.append({"group": group, "solver": name, "height_m": height, "angles": len(angles),
                                     "panels": int(panels), **dict(zip(COEFFICIENTS, map(float, difference), strict=True))})
    return rows


def main() -> int:
    """Print the measurement as a table."""
    reason = unavailable_reason()
    if reason is not None:
        print(f"The GPU pipelines cannot run on this machine: {reason}")
        return 1
    print("| group | solver | height [m] | angles | panels | " + " | ".join(COEFFICIENTS) + " |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in measure():
        height = "free air" if row["height_m"] is None else f"{row['height_m']:g}"
        print(f"| {row['group']} | {row['solver']} | {height} | {row['angles']} | {row['panels']} | "
              + " | ".join(f"{row[key]:.1e}" for key in COEFFICIENTS) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
