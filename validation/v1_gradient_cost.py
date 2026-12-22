"""Time the V1 gradient step against the V1 production coupling solve.

The V1 gradients (:func:`ventorum.gradients` with ``coupling="v1"``) run in
float64 on the device of the production coupling solve, also when that solve
runs in float32 on the GPU (see "GPU and precision behaviour of the V1
adjoint" in ``docs/theory/gradients.md``). This script measures the cost of
the float64 gradient step.

For each model (vortex lattice ``vlm`` and lifting line ``llt``), each size
and each production configuration (``cpu-float64``; ``gpu-float32`` and
``gpu-float64`` when the GPU pipelines can run), the script times two parts:

* the production coupling solve: one call of
  :func:`ventorum.viscous.alpha_correction.solve_viscous`;
* the gradient step: one call of :func:`ventorum.gradients` with
  ``coupling="v1"``, minus the time of the production coupling solves in that
  call. A timing wrapper around ``solve_viscous`` measures those solves. The
  script checks that the wrapper saw as many solves as the gradient result
  reports (``n_solves``). These solves also copy the converged state for the
  gradient (the private state hook); that time counts as solve time. The
  column ``call / solve`` gives the whole ``gradients()`` call against the
  production solve.

Each case runs ``--warmup`` times first (compilation and caches). Then the two
parts alternate ``--repeats`` times. In a GPU configuration a GPU load of
0.5 s runs before each timed part (the GPU leaves its idle clocks), and the
script synchronizes the device before and after each timed part and each
inner solve. Python garbage collection runs before each timed part and is off
during it. The table gives the median and the range (min to max) of each part
[ms] and the ratio of the medians (gradient step / production solve).

The case is a rectangular wing (aspect ratio 8, chord 1 m) at 40 m/s and an
angle of attack of 5 deg, with a tabulated section polar of lift slope 5.5 per
rad that stalls at 10 deg. The size is the number of lattice unknowns of the
full wing: ``2 * n_panels * n_chord`` for the vortex lattice and
``2 * n_panels`` for the lifting line (``n_panels`` per semi-span). A
symmetric case solves the folded half system (column ``fold``).

The script prints its numbers. Do not type them into a document by hand.
Times on a shared machine are rough guides only: run the measurement on a
quiet machine. The ``--json`` file keeps every repetition; it must be outside
the repository. The script changes the device and precision settings of
:mod:`ventorum.gpu` in its own process only.

Usage
-----
    python validation/v1_gradient_cost.py
    python validation/v1_gradient_cost.py --sizes 200 --repeats 1 --warmup 1
    python validation/v1_gradient_cost.py --models vlm --configs gpu-float32 --json PATH
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import os
import platform
import statistics
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.core.datatypes import (
    FlightCondition,
    LiftingSurface,
    SolverSettings,
    TabulatedAirfoil,
    WingSection,
)
from ventorum.viscous import alpha_correction

#: Root of the source tree that holds this script.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: The production coupling solve, kept before any timing wrapper replaces the module attribute.
SOLVE_VISCOUS = alpha_correction.solve_viscous

#: Production configurations: name -> (device setting, GPU precision setting).
CONFIGS = {
    "cpu-float64": ("cpu", "float64"),
    "gpu-float32": ("gpu", "float32"),
    "gpu-float64": ("gpu", "float64"),
}

#: Models: coupling model name -> solver type of the lattice settings.
MODELS = {"vlm": "vlm", "llt": "linear"}

#: Default sizes: lattice unknowns of the full wing.
DEFAULT_SIZES = (200, 800, 2000, 4000)

#: GPU load before each timed part of a GPU configuration [s].
GPU_WARM_S = 0.5

#: Settings of the coupling solve. Both timed parts use them (the defaults of ``gradients``).
COUPLING = {"decambering": "one_variable", "max_iter": 50, "tol": 1e-6, "relaxation": 1.0}

#: Flight condition of the case: speed [m/s] and angle of attack [deg].
V_INF = 40.0
ALPHA_DEG = 5.0


def make_wing() -> LiftingSurface:
    """Return the wing of the case: rectangular, chord 1 m, semi-span 4 m (aspect ratio 8)."""
    return LiftingSurface(
        name="Wing",
        semi_span=4.0,
        sections=[WingSection(y_frac=0.0, chord=1.0), WingSection(y_frac=1.0, chord=1.0)],
    )


def make_polar() -> TabulatedAirfoil:
    """Return the section polar of the case.

    The lift slope is 5.5 per rad up to the stall at 10 deg. It differs from
    the thin-airfoil slope 2 pi of the lattice, so the coupling correction is
    not zero and the solve needs Newton steps.
    """
    alpha = np.radians(np.linspace(-10.0, 25.0, 141))
    stall = np.radians(10.0)
    slope = 5.5
    cl = np.where(alpha <= stall, slope * alpha, slope * stall - 1.5 * (alpha - stall))
    cd = np.where(alpha <= stall, 0.01 + 0.005 * alpha**2, 0.01 + 0.005 * stall**2 + 0.4 * (alpha - stall))
    cm = np.where(alpha <= stall, -0.1 - 0.05 * alpha, -0.1 - 0.05 * stall + 0.2 * (alpha - stall))
    return TabulatedAirfoil(name="CostPolar", alpha=alpha, Cl_data=cl, Cd_data=cd, Cm_data=cm, Re=1e6)


def make_settings(model: str, unknowns: int, vlm_chord: int) -> SolverSettings:
    """Return the lattice settings of *model* for *unknowns* lattice unknowns of the full wing.

    Parameters
    ----------
    model : str
        ``"vlm"`` or ``"llt"``.
    unknowns : int
        Lattice unknowns of the full wing (both halves).
    vlm_chord : int
        Chordwise panels of the vortex lattice.

    Returns
    -------
    SolverSettings
        Settings with ``n_panels`` per semi-span.
    """
    if model == "vlm":
        per_panel = 2 * vlm_chord
        if unknowns % per_panel:
            raise ValueError(f"The vortex-lattice size {unknowns} is not a multiple of 2 * n_chord = {per_panel}.")
        return SolverSettings(solver_type=MODELS[model], n_panels=unknowns // per_panel, n_chord=vlm_chord)
    if unknowns % 2:
        raise ValueError(f"The lifting-line size {unknowns} is not even.")
    return SolverSettings(solver_type=MODELS[model], n_panels=unknowns // 2)


def synchronize(on_gpu: bool) -> None:
    """Wait for the GPU work of this process when *on_gpu* is True.

    ``torch.cuda.synchronize`` waits for all streams of the device. The Warp
    kernels run on the same device; ``warp.synchronize`` also runs when Warp
    is loaded.
    """
    if not on_gpu:
        return
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    wp = sys.modules.get("warp")
    if wp is not None:
        wp.synchronize()


def warm_gpu(seconds: float = GPU_WARM_S) -> None:
    """Keep the GPU busy for *seconds* [s]: the first work on an idle GPU runs slower."""
    import torch

    matrix = torch.randn(512, 512, device="cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    while time.perf_counter() - start < seconds:
        _ = matrix @ matrix
    torch.cuda.synchronize()


def timed(fn: Callable[[], Any], on_gpu: bool) -> tuple[Any, float]:
    """Run *fn* once; return its value and the wall time [s].

    Garbage collection runs before the call and is off during it. On the GPU,
    a warm load runs first, and the device is synchronized before and after
    the call.
    """
    gc.collect()
    if on_gpu:
        warm_gpu()
    synchronize(on_gpu)
    gc.disable()
    try:
        start = time.perf_counter()
        value = fn()
        synchronize(on_gpu)
        elapsed = time.perf_counter() - start
    finally:
        gc.enable()
    return value, elapsed


@contextlib.contextmanager
def solve_timer(on_gpu: bool) -> Iterator[list[float]]:
    """Time each call of ``solve_viscous`` in the block; yield the list of the times [s].

    The gradient code imports ``solve_viscous`` from
    :mod:`ventorum.viscous.alpha_correction` when it runs, so the wrapper
    replaces that module attribute. It also replaces the name in
    :mod:`ventorum.sensitivity.viscous` when that module holds the function.
    """
    from ventorum.sensitivity import viscous as sensitivity_viscous

    times: list[float] = []

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        synchronize(on_gpu)
        start = time.perf_counter()
        try:
            return SOLVE_VISCOUS(*args, **kwargs)
        finally:
            synchronize(on_gpu)
            times.append(time.perf_counter() - start)

    holders = [alpha_correction]
    if getattr(sensitivity_viscous, "solve_viscous", None) is SOLVE_VISCOUS:
        holders.append(sensitivity_viscous)
    for module in holders:
        module.solve_viscous = wrapper
    try:
        yield times
    finally:
        for module in holders:
            module.solve_viscous = SOLVE_VISCOUS


@dataclass
class Row:
    """Timing record of one case (model, size, production configuration)."""

    model: str
    unknowns: int
    config: str
    production: str = "-"
    gradient: str = "-"
    fold: str = "-"
    n_solves: int = 0
    partials: str = "-"
    solve_s: list[float] = field(default_factory=list)
    call_s: list[float] = field(default_factory=list)
    step_s: list[float] = field(default_factory=list)
    error: str | None = None


def run_case(model: str, unknowns: int, config: str, args: argparse.Namespace) -> Row:
    """Warm up and time one case; return its record (an error is kept in the record)."""
    row = Row(model=model, unknowns=unknowns, config=config)
    device, precision = CONFIGS[config]
    on_gpu = device == "gpu"
    if on_gpu and not gpu.available():
        row.error = f"skipped: the GPU pipelines cannot run ({gpu.unavailable_reason()})"
        return row
    try:
        gpu.set_device(device)
    except ValueError as exc:
        row.error = f"skipped: {exc}"
        return row
    gpu.set_precision(precision)
    wing, polar = make_wing(), make_polar()
    condition = FlightCondition(V_inf=V_INF, alpha=np.radians(ALPHA_DEG))

    try:
        settings = make_settings(model, unknowns, args.vlm_chord)

        def production() -> Any:
            return SOLVE_VISCOUS(wing, condition, settings, polar, model=model, **COUPLING)

        def gradient() -> tuple[Any, list[float]]:
            with solve_timer(on_gpu) as inner:
                result = vt.gradients(wing, condition, settings, outputs=args.outputs, wrt=args.wrt,
                                      coupling="v1", polars=polar, **COUPLING)
            return result, inner

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(args.warmup):
                production()
                gradient()
            for _ in range(args.repeats):
                solved, t_solve = timed(production, on_gpu)
                (grad, inner), t_call = timed(gradient, on_gpu)
                if not solved.converged:
                    raise RuntimeError("The production coupling solve did not converge.")
                if len(inner) != grad.n_solves:
                    raise RuntimeError(
                        f"The timing wrapper saw {len(inner)} production solves, but the gradient reports "
                        f"n_solves = {grad.n_solves}. The gradient code does not call solve_viscous through "
                        "its module any more: change solve_timer in this script.")
                row.solve_s.append(t_solve)
                row.call_s.append(t_call)
                row.step_s.append(t_call - sum(inner))
        dispatch = solved.details.get("dispatch") or {}
        row.production = f"{dispatch.get('device', '?')} {dispatch.get('precision', '?')}"
        row.gradient = f"{grad.device} {grad.precision_gradient}"
        row.fold = "yes" if grad.symmetric else "no"
        row.n_solves = int(grad.n_solves)
        row.partials = str(grad.partials)
    except Exception as exc:  # A failed case must not stop a long unattended run.
        row.error = f"{type(exc).__name__}: {exc}"
    finally:
        if on_gpu:
            import torch

            gc.collect()
            torch.cuda.empty_cache()
    return row


def _ms(values: list[float]) -> str:
    """Return the median and the range of *values* [s] as text in ms."""
    if not values:
        return "-"
    ms = [1e3 * v for v in values]

    def fmt(x: float) -> str:
        return f"{x:.1f}" if abs(x) >= 10.0 else f"{x:.2f}"

    return f"{fmt(statistics.median(ms))} ({fmt(min(ms))} to {fmt(max(ms))})"


def _ratio(part: list[float], solve: list[float]) -> str:
    """Return the ratio of the medians of *part* and *solve* [s]."""
    if not part or not solve:
        return "-"
    return f"{statistics.median(part) / statistics.median(solve):.2f}"


def table(rows: Sequence[Row]) -> list[str]:
    """Return the Markdown table of the records."""
    lines = [
        "| model | unknowns | config | production ran | gradient ran | partials | fold | solves in call "
        "| production solve [ms] median (range) | gradient step [ms] median (range) | step / solve | call / solve |",
        "| --- | ---: | --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if r.error is not None:
            lines.append(f"| {r.model} | {r.unknowns} | {r.config} | see notes | - | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {r.model} | {r.unknowns} | {r.config} | {r.production} | {r.gradient} | {r.partials} | {r.fold} "
            f"| {r.n_solves} | {_ms(r.solve_s)} | {_ms(r.step_s)} | {_ratio(r.step_s, r.solve_s)} "
            f"| {_ratio(r.call_s, r.solve_s)} |")
    return lines


def header(args: argparse.Namespace) -> list[str]:
    """Return the header lines: import path, versions, threads, GPU and settings."""
    module = Path(vt.__file__).resolve()
    lines = ["# V1 gradient cost", "", f"- ventorum {vt.__version__}: `{module}`"]
    if REPO_ROOT not in module.parents:
        lines.append("- WARNING: this ventorum is not the tree of this script. Set PYTHONPATH to the tree.")
    try:
        import torch

        torch_text = f"PyTorch {torch.__version__}, {torch.get_num_threads()} threads"
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except ImportError:
        torch_text, gpu_name = "PyTorch not installed", None
    lines.append(f"- Python {platform.python_version()}, NumPy {np.__version__}, {torch_text}")
    env = ", ".join(f"{k}={os.environ.get(k, 'unset')}" for k in
                    ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    lines.append(f"- Threads: {env}")
    lines.append(f"- GPU: {gpu_name or 'none'}; pipelines {'available' if gpu.available() else 'not available'}")
    lines.append(
        f"- Case: rectangular wing, aspect ratio 8, V_inf {V_INF} m/s, alpha {ALPHA_DEG} deg, polar slope 5.5 per rad; "
        f"VLM n_chord {args.vlm_chord}")
    lines.append(f"- Outputs {list(args.outputs)}, inputs {list(args.wrt)}, warm-up {args.warmup}, repeats {args.repeats}")
    lines.append(f"- Started {datetime.now().isoformat(timespec='seconds')}")
    return lines


def _names(text: str, allowed: Sequence[str] | None, label: str) -> tuple[str, ...]:
    """Return the comma-separated names of *text*; refuse a name outside *allowed*."""
    names = tuple(s.strip() for s in text.split(",") if s.strip())
    if not names:
        raise argparse.ArgumentTypeError(f"{label}: give at least one name.")
    if allowed is not None:
        bad = [n for n in names if n not in allowed]
        if bad:
            raise argparse.ArgumentTypeError(f"{label}: unknown {bad}; use names from {list(allowed)}.")
    return names


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Return the command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--models", default="vlm,llt", type=lambda s: _names(s, tuple(MODELS), "--models"),
                        help="Comma-separated models: vlm, llt (default: both).")
    parser.add_argument("--sizes", default=",".join(str(n) for n in DEFAULT_SIZES),
                        type=lambda s: tuple(int(n) for n in _names(s, None, "--sizes")),
                        help="Comma-separated lattice unknowns of the full wing (default: 200,800,2000,4000).")
    parser.add_argument("--configs", default=",".join(CONFIGS), type=lambda s: _names(s, tuple(CONFIGS), "--configs"),
                        help="Comma-separated production configurations (default: all three).")
    parser.add_argument("--repeats", type=int, default=5, help="Timed repetitions per case (default 5).")
    parser.add_argument("--warmup", type=int, default=1, help="Untimed calls of both parts per case (default 1).")
    parser.add_argument("--outputs", default="CL,CD,Cm", type=lambda s: _names(s, None, "--outputs"),
                        help="Comma-separated scalar outputs of the gradient (default CL,CD,Cm).")
    parser.add_argument("--wrt", default="alpha", type=lambda s: _names(s, None, "--wrt"),
                        help="Comma-separated inputs of the gradient (default alpha).")
    parser.add_argument("--vlm-chord", type=int, default=4, help="Chordwise panels of the vortex lattice (default 4).")
    parser.add_argument("--json", default=None, help="Write every repetition to this JSON file (outside the repository).")
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")
    if args.warmup < 0:
        parser.error("--warmup must not be negative.")
    if args.vlm_chord < 1:
        parser.error("--vlm-chord must be at least 1.")
    if args.json is not None:
        path = Path(args.json).resolve()
        if path == REPO_ROOT or REPO_ROOT in path.parents:
            parser.error("--json must be outside the repository: timing numbers are not committed.")
        args.json = path
    return args


def main(argv: Sequence[str] | None = None) -> int:
    """Run the measurement; return 0, or 1 when a case failed (a skipped GPU case is not a failure)."""
    args = parse_args(argv)
    print("\n".join(header(args)), flush=True)
    print(flush=True)
    rows: list[Row] = []
    cases = [(m, n, c) for m in args.models for n in args.sizes for c in args.configs]
    start = time.perf_counter()
    for i, (model, unknowns, config) in enumerate(cases, 1):
        row = run_case(model, unknowns, config, args)
        rows.append(row)
        status = row.error if row.error is not None else (
            f"solve {_ms(row.solve_s)} ms, step {_ms(row.step_s)} ms, "
            f"step / solve {_ratio(row.step_s, row.solve_s)}")
        print(f"[{i}/{len(cases)}] {model} {unknowns} {config}: {status} "
              f"(elapsed {time.perf_counter() - start:.0f} s)", flush=True)
    print()
    print("\n".join(table(rows)))
    notes = [f"- {r.model} {r.unknowns} {r.config}: {r.error}" for r in rows if r.error is not None]
    if notes:
        print()
        print("Notes:")
        print("\n".join(notes))
    print()
    print(f"Gradient step = time of the gradients() call minus the time of its production solves. "
          f"Total time {time.perf_counter() - start:.0f} s.")
    if args.json is not None:
        payload = {
            "header": header(args),
            "coupling": COUPLING,
            "rows": [dataclasses.asdict(r) for r in rows],
        }
        args.json.write_text(json.dumps(payload, indent=1), encoding="utf-8")
        print(f"Wrote {args.json}")
    failed = [r for r in rows if r.error is not None and not r.error.startswith("skipped")]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
