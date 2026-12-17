# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Make public front-page data from the repository's cases and black-box tools.

Run only with permission to measure performance. The default marks all data
provisional. Use --final on a quiet machine for publication measurements.
Raw tool files stay in --out, outside the repository. Public JSON contains
only selected coefficients, timings, versions and hardware model names.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import time

import numpy as np

import ventorum as vt
from ventorum import gpu

from validation.speed import cases, runner
from validation.speed.base import CONVERGENCE_TOL, refuse_inside_repository

ROOT = Path(__file__).absolute().parents[2]
DATA = ROOT / "docs/_static/readme/data"
GENERATOR = "validation/readme/run_readme_benchmarks.py"
DISPLAY = {"ventorum": "Ventorum", "avl": "AVL", "vspaero": "VSPAERO / OpenVSP",
           "aerosandbox": "AeroSandbox", "machupx": "MachUpX", "flow5": "Flow5"}


@contextmanager
def device(name):
    """Temporarily select the execution device without changing a profile."""
    previous = gpu.get_device()
    gpu.set_device(name)
    try:
        yield
    finally:
        gpu.set_device(previous)


def machine_description():
    """Read model names and versions, without machine or account identifiers."""
    import torch

    model = "unknown"
    physical = None
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            model = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
            capture_output=True, text=True, timeout=30,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode == 0 and result.stdout.strip().isdigit():
            physical = int(result.stdout.strip())
    elif platform.system() == "Linux":
        info = Path("/proc/cpuinfo").read_text(encoding="utf-8")
        match = re.search(r"^model name\s*:\s*(.+)$", info, re.M)
        if match:
            model = match[1].strip()
    return {
        "cpu_model": model, "physical_cores": physical, "logical_cores": os.cpu_count(),
        "gpu_model": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_available": bool(gpu.available()),
        "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
        "torch": torch.__version__, "ventorum": vt.__version__,
        "thread_limits": {key: os.environ.get(key) for key in (
            "NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
    }


def tool_version(name, folder, record):
    """Read versions from tool output, never from another tool's source."""
    if name == "ventorum":
        return vt.__version__
    if name == "avl":
        from validation.avl.avl_output import parse_banner
        from validation.avl.avl_run import STDOUT_FILENAME

        for path in folder.rglob(STDOUT_FILENAME):
            try:
                return parse_banner(path.read_text(encoding="utf-8", errors="replace")).split()[-1]
            except ValueError:
                continue
        return None
    if name in ("aerosandbox", "machupx"):
        match = re.search(r"(?:AeroSandbox|MachUpX) ([\w.+-]+)", record.get("mesh_label") or "")
        return match[1] if match else None
    if name == "vspaero":
        for path in folder.rglob("geom_info.json"):
            return str(json.loads(path.read_text(encoding="utf-8"))["tool_version"])
    return None


def public_record(raw, version):
    """Keep an allowlist of public numeric fields and fixed status messages."""
    name = raw["tool"]
    result = {key: raw.get(key) for key in (
        "tool", "ok", "skipped", "mesh", "converged", "cl_change", "cdi_change",
        "angles_deg", "CL", "CDi", "median_s", "samples_s", "repeats")}
    result["label"] = DISPLAY.get(name, name)
    result["version"] = version
    result["black_box"] = name != "ventorum"
    result["status"] = "converged" if raw.get("converged") else "mesh limit reached"
    if raw.get("skipped"):
        result["status"] = ("no documented batch mode" if name == "flow5"
                            else "unavailable; see harness requirements")
    elif not raw.get("ok"):
        # A timeout is a limit of this harness, not a failure of the tool.
        timeout = re.search(r"timed out after ([\d.]+) s", raw.get("reason") or "")
        result["status"] = (f"timed out after {float(timeout[1]):g} s" if timeout
                            else "failed; see external run log")
    result["settings"] = {
        "ventorum": "VLM, CPU float64, 4 chordwise panels, default freestream wake",
        "avl": "VLM, 4 chordwise panels, body wake; one process per angle",
        "vspaero": "VLM, half model, X-Z symmetry, 12 wake iterations, all CPU cores",
        "aerosandbox": "VLM, 10 chordwise panels, cosine spacing, no symmetric solve",
        "machupx": "linear lifting line, cosine clustering",
        "flow5": "not run",
    }.get(name, "")
    return result


def checked_samples(call, args, repeats):
    """Time valid harness sweeps after one discarded warm-up sweep."""
    warm = call(*args)
    if not warm.ok:
        raise RuntimeError("Warm-up sweep failed.")
    samples = []
    for _ in range(repeats):
        result = call(*args)
        values = result.CL + result.CDi
        if (not result.ok or not values or any(v is None for v in values)
                or not np.all(np.isfinite(values)) or result.elapsed_s <= 0):
            raise RuntimeError("Timed sweep failed.")
        samples.append(float(result.elapsed_s))
    return statistics.median(samples), samples


def cross_tool_data(out, quick, repeats, timeout, selected, accuracy_only):
    """Use the existing convergence rule and the existing adapters unchanged."""
    all_cases = []
    angles = cases.sweep_angles(quick)
    with device("cpu"):
        for spec in cases.case_list(quick):
            aircraft = spec["build"]()
            aircraft.compute_reference_values()
            entries = {}
            for name in selected:
                print(f"Cross-tool: {spec['id']} / {name}", flush=True)
                folder = out / "runs" / f"{spec['id']}_{name}"
                folder.mkdir(parents=True, exist_ok=True)
                adapter = runner.ADAPTERS[name]
                raw = runner.converge_tool(adapter, aircraft, angles, folder, timeout)
                # Diagnostics may contain local paths, so keep them outside the repository.
                write_json(folder / "convergence_record.json", raw)
                version = tool_version(name, folder, raw)
                if raw.get("ok") and raw.get("converged") and not accuracy_only:
                    # Keep the adapter's timing boundary, but reject failed samples.
                    if name == "ventorum":
                        args = (aircraft, int(raw["mesh"]), angles, folder, timeout)
                    else:
                        args = (None, aircraft, int(raw["mesh"]), angles, folder, timeout)
                    try:
                        raw["median_s"], raw["samples_s"] = checked_samples(adapter.run_sweep, args, repeats)
                        raw["repeats"] = repeats
                    except RuntimeError:
                        raw["median_s"], raw["samples_s"] = None, []
                        raw["repeats"] = 0
                entry = public_record(raw, version)
                if raw.get("ok") and not version:
                    # A tool without an observed version cannot support a speed claim.
                    entry.update(median_s=None, samples_s=[], repeats=0,
                                 status="version unavailable; timing withheld")
                entries[name] = entry
                print(f"  {entry['status']}; mesh={entry['mesh']}; version={version}", flush=True)
            all_cases.append({"id": spec["id"], "label": spec["label"], "tools": entries})
    return all_cases


def measure(call, repeats, use_gpu=False):
    """Return warm-call median and samples [s], plus the last result."""
    import torch

    call()
    samples = []
    for _ in range(repeats):
        if use_gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()
        result = call()
        if use_gpu:
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return {"median_s": statistics.median(samples), "samples_s": samples}, result


def coefficients(results):
    """Return CL, CDi and Cm [-] and refuse failed or non-finite solves."""
    if not isinstance(results, list):
        results = [results]
    if not all(r.converged for r in results):
        raise RuntimeError("A benchmark solve did not converge.")
    values = np.array([[r.totals.CL, r.totals.CDi, r.totals.Cm] for r in results])
    if not np.all(np.isfinite(values)):
        raise RuntimeError("A benchmark coefficient is not finite.")
    return values


def device_cases(args):
    """Return the small, batch and large VLM workloads with full-panel counts."""
    rows = [
        ("small solve", args.small_span, args.small_chord, 1),
        ("batch sweep", args.batch_span, args.batch_chord, args.batch_cases),
        ("large solve", args.single_span, args.single_chord, 1),
    ]
    return [{"case": name, "n_panels": span, "n_chord": chord, "cases": count,
             "total_panels": 2 * span * chord} for name, span, chord, count in rows]


def device_benchmarks(args, repeats):
    """Compare CPU and GPU on identical VLM meshes and validate dispatch."""
    aircraft = cases.build_rect()
    angles = np.linspace(-4.0, 10.0, args.batch_cases)
    records = []
    for spec in device_cases(args):
        kind, count = spec["case"], spec["n_panels"]
        settings = vt.SolverSettings(solver_type="vlm", n_panels=count, n_chord=spec["n_chord"])

        def solve(kind=kind, settings=settings):
            if kind == "batch sweep":
                result = vt.analyze_sweep(aircraft, angles, V_inf=cases.V_INF, settings=settings)
            else:
                result = vt.analyze(aircraft, alpha_deg=4.0, V_inf=cases.V_INF, settings=settings)
            coefficients(result)
            return result

        print(f"Device benchmark: {kind}", flush=True)
        with device("cpu"):
            cpu, cpu_result = measure(solve, repeats)
        reference = coefficients(cpu_result)
        record = {"case": kind, "n_panels": count, "n_chord": settings.n_chord,
                  "total_panels": spec["total_panels"],
                  "cases": len(angles) if kind == "batch sweep" else 1,
                  "angles_deg": angles.tolist() if kind == "batch sweep" else [4.0],
                  "cpu": cpu, "gpu": None, "gpu_status": "CUDA or Warp unavailable",
                  "cpu_coefficients": reference.tolist(), "gpu_coefficients": None,
                  "coefficient_order": ["CL", "CDi", "Cm"], "gpu_precision": "float32"}
        if gpu.available():
            previous_precision = gpu.get_precision()
            try:
                gpu.set_precision("float32")
                with device("gpu"):
                    measured, gpu_result = measure(solve, repeats, use_gpu=True)
                result_list = gpu_result if isinstance(gpu_result, list) else [gpu_result]
                if not all(r.details.get("dispatch", {}).get("device") == "gpu" for r in result_list):
                    record["gpu_status"] = "CPU fallback; GPU timing withheld"
                else:
                    values = coefficients(gpu_result)
                    # Float32 parity rule with a floor for zero coefficients.
                    bounds = 1e-5 * np.maximum(np.max(np.abs(reference), axis=0), 1e-9)
                    np.testing.assert_array_less(
                        np.abs(values - reference), np.broadcast_to(bounds + 1e-14, values.shape))
                    record.update(gpu=measured, gpu_status="measured", gpu_coefficients=values.tolist())
            except Exception as exc:  # noqa: BLE001 - retain the CPU result and the failed GPU status
                write_json(args.out / "devices" / (kind.replace(" ", "_") + "_gpu_error.json"),
                           {"reason": str(exc)})
                record["gpu_status"] = "GPU solve or parity failed; timing withheld"
            finally:
                gpu.set_precision(previous_precision)
        records.append(record)
    return records


def feature_benchmark(quick, repeats):
    """Compare a full derivative matrix with separate group calls on the CPU."""
    aircraft = cases.build_rect()
    aircraft.surfaces[0].controls = [vt.ControlSurface(
        name="flap", eta_start=0.0, eta_end=1.0, hinge_x_c=0.75, deflection=0.0)]
    condition = vt.FlightCondition(V_inf=cases.V_INF, alpha=np.radians(3.0))
    settings = vt.SolverSettings(solver_type="vlm", n_panels=12 if quick else 40, n_chord=16)
    groups = ("static", "control", "rate")

    def together():
        return vt.derivative_matrix(aircraft, condition, settings, groups=groups)

    def separate():
        return [vt.derivative_matrix(aircraft, condition, settings, groups=(g,)) for g in groups]

    print("Feature benchmark: derivative matrix", flush=True)
    with device("cpu"):
        combined, matrix = measure(together, repeats)
        individual, parts = measure(separate, repeats)
    assert matrix.columns == tuple(c for part in parts for c in part.columns)
    reference = np.column_stack([part.matrix for part in parts])
    np.testing.assert_allclose(matrix.matrix, reference, rtol=1e-12, atol=1e-14)
    return {"case": "Static, flap and rate derivatives", "solver": "vlm",
            "n_panels": settings.n_panels, "n_chord": settings.n_chord,
            "combined": combined, "separate": individual, "columns": list(matrix.columns),
            "rows": list(matrix.rows), "matrix": matrix.matrix.tolist(),
            "max_abs_difference": float(np.max(np.abs(matrix.matrix - reference)))}


def verification_data():
    """Recompute the elliptic and Glauert cases of the verification report."""
    from validation import run_verification as verification
    from ventorum.reference import elliptic_wing_cl_alpha, glauert_monoplane

    rows = []
    with device("cpu"):
        for ar in (4.0, 8.0, 16.0):
            for a0f in (1.0, 0.9):
                ac = verification.elliptic(ar, a0=a0f * 2 * np.pi)
                slope = elliptic_wing_cl_alpha(verification.ar_of(ac), a0f * 2 * np.pi)
                for solver in ("fourier", "linear", "nonlinear"):
                    totals = verification.run(ac, solver, section_point="quarter_chord")
                    rows.append({"reference": "elliptic", "AR": ar, "a0_fraction": a0f,
                                 "solver": solver, "slope_reference_per_rad": slope,
                                 "slope_per_rad": verification.lift_slope(totals, solver),
                                 "e_reference": 1.0, "e": totals.e})
        for ar in (4.0, 6.0, 8.0, 10.0):
            for taper in (1.0, 0.5, 0.25):
                slope, efficiency = glauert_monoplane(ar, taper)
                ac = verification.tapered(ar, taper, straight_qc=True)
                for solver, count in (("fourier", 60), ("linear", 40)):
                    totals = verification.run(ac, solver, n=count, section_point="quarter_chord")
                    rows.append({"reference": "glauert", "AR": ar, "taper": taper,
                                 "solver": solver, "slope_reference_per_rad": slope,
                                 "slope_per_rad": verification.lift_slope(totals, solver),
                                 "e_reference": efficiency, "e": totals.e})
    return rows


def write_json(path, data, *, compact=False):
    """Write portable strict JSON. Paths and raw errors are not accepted fields."""
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"separators": (",", ":")} if compact else {"indent": 2}
    path.write_text(json.dumps(data, allow_nan=False, **options) + "\n", encoding="utf-8")


def argument_parser():
    """Return the command-line options for all front-page measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Raw work folder outside the repository.")
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--quick", action="store_true", help="Small pipeline check, never final data.")
    parser.add_argument("--full", action="store_true", help="All four harness cases and the full angle sweep.")
    parser.add_argument("--final", action="store_true", help="Quiet-machine publication run; five repeats.")
    parser.add_argument("--accuracy-only", action="store_true", help="No timing repeats or device benchmarks.")
    parser.add_argument("--tools", default=",".join(runner.ADAPTERS))
    parser.add_argument("--timeout", type=float, default=300.0, help="Timeout per external sweep [s].")
    parser.add_argument("--families", default="llt,vlm,3dp", help="Comma-separated solver families.")
    parser.add_argument("--airfoils", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--airfoil-panels", type=int, default=160)
    parser.add_argument("--publish-airfoil-throughput", action="store_true",
                        help="Write the polar timings to the public data (held by default).")
    parser.add_argument("--airfoil-tools", default="cpu,batch_cpu,batch_gpu,xfoil")
    parser.add_argument("--sections", default="cross,devices,unsteady,airfoils,hero,wake,verification",
                        help="Independent data sections, comma-separated; all by default.")
    parser.add_argument("--repeats", type=int, default=None, help="Measured repeats; final runs require five.")
    for option, default in (("small-span", 16), ("small-chord", 4), ("batch-span", 128),
                            ("batch-chord", 8), ("batch-cases", 256), ("single-span", 256), ("single-chord", 16)):
        parser.add_argument("--" + option, type=int, default=default)
    return parser


def output_directory(path):
    """Resolve the raw folder before a subprocess changes its working folder."""
    return refuse_inside_repository(Path(path), ROOT)


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    if args.final and (args.quick or args.accuracy_only):
        parser.error("A final run requires all benchmarks and the full cases.")
    selected = [name.strip() for name in args.tools.split(",")]
    if any(name not in runner.ADAPTERS for name in selected):
        parser.error("Unknown tool name.")
    if args.final and set(selected) != set(runner.ADAPTERS):
        parser.error("A final run must attempt every harness tool.")
    families = args.families.split(",")
    airfoil_tools = args.airfoil_tools.split(",")
    all_airfoil_tools = {"cpu", "batch_cpu", "batch_gpu", "xfoil"}
    sections = set(args.sections.split(","))
    all_sections = {"cross", "devices", "unsteady", "airfoils", "hero", "wake", "verification"}
    if (set(families) - {"llt", "vlm", "3dp"} or sections - all_sections
            or set(airfoil_tools) - all_airfoil_tools):
        parser.error("Unknown family or data section.")
    if args.quick and args.full:
        parser.error("Choose quick or full cases.")
    if args.final and (set(families) != {"llt", "vlm", "3dp"} or not args.airfoils
                       or sections != all_sections or args.repeats not in (None, 5)
                       or set(airfoil_tools) != all_airfoil_tools):
        parser.error("A final run requires all families and data sections, with five repeats.")
    if min(args.small_span, args.small_chord, args.batch_span, args.batch_chord,
           args.batch_cases, args.single_span, args.single_chord, args.airfoil_panels) < 1:
        parser.error("Mesh sizes and case counts must be positive.")
    if args.repeats is not None and args.repeats < 1:
        parser.error("Repeats must be positive.")
    if args.airfoil_panels % 2:
        parser.error("The airfoil panel count must be even.")
    args.out = output_directory(args.out)
    args.out.mkdir(parents=True, exist_ok=True)
    repeats = args.repeats if args.repeats is not None else 1 if args.quick else 5
    common = {"schema_version": 1, "generator": GENERATOR, "provisional": not args.final,
              "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
              "machine": machine_description()}
    benchmarks = dict(common, quick=args.quick, repeats=repeats,
                      convergence_tolerance=CONVERGENCE_TOL,
                      method="Each tool must pass both CL and CDi mesh refinement checks. This is not an error bound against experiment.",
                      timing="Warm calls. Python tools: solve loop only. AVL: process and file I/O per angle. VSPAERO: geometry and analysis. No import time for Python tools.",
                      cases=[])
    # Partial pipeline checks keep existing sections and their own provenance.
    existing = args.data_dir / "benchmarks.json"
    if sections != all_sections and existing.exists() and not args.accuracy_only:
        benchmarks = json.loads(existing.read_text(encoding="utf-8"))
        benchmarks["provisional"] = True
    from validation.readme.airfoil_data import collect_airfoils
    from validation.readme.example_data import hero_data, unsteady_benchmarks, wake_data
    from validation.readme.family_data import family_data

    if "cross" in sections:
        benchmarks["cases"] = cross_tool_data(args.out, args.quick, repeats, args.timeout, selected, args.accuracy_only)
        benchmarks["families"] = family_data(args.out, args.quick, repeats, args.timeout, families,
                                             benchmarks["cases"], args.accuracy_only)
        # Full cross-tool tables stay in the external folder. Publish only the
        # rectangular case used by the front-page comparison figures.
        write_json(args.out / "full_comparisons.json", dict(common, cases=benchmarks["cases"],
                                                           families=benchmarks["families"]))
        benchmarks["cases"] = benchmarks["cases"][:1]
        benchmarks["families"] = [dict(group, cases=group["cases"][:1]) for group in benchmarks["families"]]
        accuracy = dict(common, cases=benchmarks["cases"], families=benchmarks["families"],
                        convergence_tolerance=CONVERGENCE_TOL)
        write_json(args.data_dir / "accuracy.json", accuracy)
        if not args.accuracy_only:
            write_json(existing, benchmarks)
    if not args.accuracy_only:
        if "devices" in sections:
            benchmarks["devices"] = device_benchmarks(args, repeats)
            write_json(existing, benchmarks)
        if "unsteady" in sections:
            benchmarks["unsteady"] = unsteady_benchmarks(args.quick, repeats, args.out / "unsteady")
            benchmarks.pop("feature", None)
            write_json(existing, benchmarks)
    if args.airfoils and "airfoils" in sections:
        airfoils = collect_airfoils(args.out / "airfoils", repeats, args.timeout,
                                   args.airfoil_panels, args.accuracy_only, airfoil_tools)
        airfoil_file = args.data_dir / "airfoils.json"
        if set(airfoil_tools) != all_airfoil_tools and airfoil_file.exists():
            earlier = json.loads(airfoil_file.read_text(encoding="utf-8"))
            for case, previous in zip(airfoils["cases"], earlier["cases"]):
                for key in ("airfoil", "Re", "mach", "ncrit", "xtr", "angles_deg"):
                    if case[key] != previous[key]:
                        raise ValueError("Partial airfoil runs require the same cases and angle list.")
                case["tools"] = dict(previous["tools"], **case["tools"])
            airfoils["throughput"] = [r for r in earlier["throughput"] if r["tool"] not in airfoil_tools] + airfoils["throughput"]
        # The owner holds the polar throughput until the Ventorum-2D speed work is done.
        airfoils["throughput_published"] = bool(args.publish_airfoil_throughput)
        if not args.publish_airfoil_throughput:
            write_json(args.out / "airfoils" / "throughput_held.json", airfoils["throughput"])
            airfoils["throughput"] = []
        write_json(args.data_dir / "airfoils.json", dict(common, **airfoils))
    if "hero" in sections:
        print("Hero: VLM and 3DP wing and V-tail with aileron, flap and ruddervator; no timing", flush=True)
        write_json(args.data_dir / "hero.json", dict(common, **hero_data()), compact=True)
    if "wake" in sections:
        print("Wake animation: public gust-response snapshots; no timing", flush=True)
        write_json(args.data_dir / "wake.json", dict(common, **wake_data()), compact=True)
    if "verification" in sections:
        print("Verification: elliptic wing and Glauert monoplane", flush=True)
        write_json(args.data_dir / "verification.json", dict(common, rows=verification_data()))
    print("Completed requested front-page data sections.", flush=True)


if __name__ == "__main__":
    main()
