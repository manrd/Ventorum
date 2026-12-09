# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Apply the existing speed-harness cases and convergence rule by family.

OpenVSP thick and thin sets use the documented Analysis Manager API:
https://openvsp.org/api_docs/latest/group___analysis.html
The thick-surface run changes only the two geometry sets of the existing
VSPAERO adapter. Its existing NACA 0012 geometry, wake and parsers stay active.
"""

from contextlib import contextmanager
import copy
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np

import ventorum as vt
from ventorum import gpu
from validation.speed import adapter_aerosandbox, adapter_ventorum, adapter_vspaero, cases, runner
from validation.speed.base import SweepResult, failed_result, skipped_result


@contextmanager
def selected_device(name, precision="float64"):
    """Restore device and precision after a benchmark or a failed call."""
    old_device, old_precision = gpu.get_device(), gpu.get_precision()
    gpu.set_device(name)
    gpu.set_precision(precision)
    try:
        yield
    finally:
        gpu.set_device(old_device)
        gpu.set_precision(old_precision)


def thick_script(*args, **kwargs):
    """Select thick surfaces in both documented VSPAERO analysis inputs."""
    text = _thin_script(*args, **kwargs)
    return text.replace('"GeomSet", noSet', '"GeomSet", allSet').replace(
        '"ThinGeomSet", allSet', '"ThinGeomSet", noSet')


_thin_script = adapter_vspaero.analysis_script_text


class VentorumFamily:
    """Harness-compatible adapter with an explicit solver and device."""

    TOOL_NAME = "ventorum"
    MESHES = adapter_ventorum.MESHES

    def __init__(self, solver, execution="cpu"):
        self.solver = solver
        self.execution = execution
        self.last_results = None

    def describe_mesh(self, mesh):
        """Return the span count and the fixed harness chord count."""
        chord = cases.N_CHORD if self.solver in ("vlm", "panel3d") else 1
        return f"span {mesh}, chord {chord}, {self.solver} {self.execution}"

    def run_sweep(self, aircraft, mesh, angles, workdir=None, timeout=None):
        """Run one sweep; elapsed time [s] includes the public solver call."""
        if self.execution == "gpu" and not gpu.available():
            return skipped_result("ventorum", aircraft.name, "CUDA or Warp unavailable")
        geometry = copy.deepcopy(aircraft)
        if self.solver == "panel3d":
            for surface in geometry.surfaces:
                for section in surface.sections:
                    section.shape = "NACA 0012"
        settings = vt.SolverSettings(solver_type=self.solver, n_panels=mesh, n_chord=cases.N_CHORD)
        try:
            with selected_device(self.execution):
                if self.execution == "gpu":
                    import torch

                    torch.cuda.synchronize()
                start = time.perf_counter()
                results = vt.analyze_sweep(geometry, np.asarray(angles), V_inf=cases.V_INF, settings=settings)
                if self.execution == "gpu":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
            self.last_results = results
            if not all(r.converged for r in results):
                raise RuntimeError("A solver point did not converge.")
            if self.execution == "gpu" and not all(
                    r.details.get("dispatch", {}).get("device") == "gpu" for r in results):
                return skipped_result("ventorum", aircraft.name, "CPU fallback; GPU timing withheld")
            values = np.array([[r.totals.CL, r.totals.CDi] for r in results])
            if not np.all(np.isfinite(values)):
                raise RuntimeError("Non-finite solver output.")
        except Exception as exc:  # noqa: BLE001 - the raw diagnostic stays outside the repository
            return failed_result("ventorum", aircraft.name, self.describe_mesh(mesh), angles, str(exc))
        return SweepResult(tool="ventorum", case_id=aircraft.name, mesh_label=self.describe_mesh(mesh),
                           mesh=mesh, angles_deg=list(angles), CL=values[:, 0].tolist(),
                           CDi=values[:, 1].tolist(), ok=True, elapsed_s=elapsed)


def family_data(out, quick, repeats, timeout, families, base_cases, accuracy_only=False):
    """Collect separate lifting-line, vortex-lattice and thick-panel records."""
    from validation.readme.run_readme_benchmarks import checked_samples, public_record, tool_version, write_json

    groups = []
    for family in families:
        records = []
        for spec in cases.case_list(quick):
            aircraft = spec["build"]()
            aircraft.compute_reference_values()
            entries = {}
            if family == "vlm":
                source = next(c for c in base_cases if c["id"] == spec["id"])
                entries = {k: copy.deepcopy(v) for k, v in source["tools"].items()
                           if k in ("ventorum", "avl", "vspaero", "aerosandbox")}
                if "ventorum" in entries:
                    entries["ventorum"]["label"] = "Ventorum-VLM CPU"
                    adapters = {}
                else:
                    adapters = {"ventorum": VentorumFamily("vlm")}
            elif family == "llt":
                adapters = {"linear": VentorumFamily("linear"), "nonlinear": VentorumFamily("nonlinear"),
                            "machupx": runner.ADAPTERS["machupx"], "aerosandbox": adapter_aerosandbox}
            else:
                adapters = {"panel3d": VentorumFamily("panel3d"), "vspaero": adapter_vspaero,
                            "flow5": runner.ADAPTERS["flow5"]}
            for name, adapter in adapters.items():
                print(f"Family {family}: {spec['id']} / {name}", flush=True)
                folder = out / "families" / family / spec["id"] / name
                folder.mkdir(parents=True, exist_ok=True)
                with family_adapter(family, name):
                    raw = runner.converge_tool(adapter, aircraft, cases.sweep_angles(quick), folder, timeout)
                    write_json(folder / "convergence_record.json", raw)
                    version = tool_version(raw["tool"], folder, raw)
                    if raw.get("ok") and raw.get("converged") and not accuracy_only:
                        args = (aircraft, raw["mesh"], raw["angles_deg"], folder, timeout)
                        if raw["tool"] != "ventorum":
                            args = (None, *args)
                        try:
                            raw["median_s"], raw["samples_s"] = checked_samples(adapter.run_sweep, args, repeats)
                            raw["repeats"] = repeats
                        except RuntimeError as exc:
                            write_json(folder / "timing_error.json", {"reason": str(exc)})
                    entry = public_record(raw, version)
                if name in ("linear", "nonlinear", "panel3d", "ventorum"):
                    label = {"llt": "LLT " + name, "3dp": "3DP", "vlm": "VLM"}[family]
                    entry["label"] = f"Ventorum-{label} CPU"
                    entry["settings"] = adapter.describe_mesh(raw["mesh"])
                    entry["device"] = "cpu"
                elif family == "llt" and name == "aerosandbox":
                    entry["label"] = "AeroSandbox LLT"
                    entry["settings"] = "NonlinearLiftingLine, default sections, CDi only, cosine span mesh"
                elif family == "3dp" and name == "vspaero":
                    entry["label"] = "VSPAERO panels"
                    entry["settings"] = "Thick NACA 0012 surfaces, half model, X-Z symmetry, 12 wake iterations"
                entries[name] = entry
                print(f"  {entry['status']}; mesh={entry['mesh']}", flush=True)
            for name, solver in ({"ventorum": "vlm"} if family == "vlm" else
                                 {"linear": "linear", "nonlinear": "nonlinear"} if family == "llt" else
                                 {"panel3d": "panel3d"}).items():
                cpu = entries[name]
                entry = copy.deepcopy(cpu)
                entry.update(label=cpu["label"].replace("CPU", "GPU"), device="gpu", precision="float64",
                             median_s=None, samples_s=[], repeats=0, parity_passed=False,
                             ok=False, skipped=True, status="CPU mesh unavailable or unconverged")
                if cpu["ok"] and cpu["converged"]:
                    adapter = VentorumFamily(solver, "gpu")
                    result = adapter.run_sweep(aircraft, cpu["mesh"], cpu["angles_deg"])
                    entry["status"] = "CUDA unavailable or CPU fallback" if result.skipped else "GPU solve failed"
                    if result.ok:
                        ref = np.array([cpu["CL"], cpu["CDi"]])
                        val = np.array([result.CL, result.CDi])
                        bound = 1e-12 * np.maximum(np.max(np.abs(ref), axis=1, keepdims=True), 1e-14) + 1e-14
                        passed = bool(np.all(np.abs(val - ref) <= bound))
                        entry.update(ok=True, skipped=False, CL=result.CL, CDi=result.CDi,
                                     parity_passed=passed, status="converged" if passed else "GPU parity failed; timing withheld")
                        if passed and not accuracy_only:
                            args = (aircraft, cpu["mesh"], cpu["angles_deg"])
                            try:
                                entry["median_s"], entry["samples_s"] = checked_samples(adapter.run_sweep, args, repeats)
                                entry["repeats"] = repeats
                            except RuntimeError:
                                entry["status"] = "GPU timing failed; timing withheld"
                entries[name + "_gpu"] = entry
            for entry in entries.values():
                entry["family"] = family
            records.append({"id": spec["id"], "label": spec["label"], "tools": entries})
        groups.append({"family": family, "cases": records})
    return groups


@contextmanager
def family_adapter(family, name):
    """Select documented inputs temporarily without editing the speed harness."""
    if family == "llt" and name == "aerosandbox":
        with (patch.object(adapter_aerosandbox, "HELPER", Path(__file__).absolute().with_name("run_lifting_line.py")),
              patch.object(adapter_aerosandbox, "describe_mesh", lambda mesh: f"span {mesh}, NonlinearLiftingLine")):
            yield
    elif family == "3dp" and name == "vspaero":
        with patch.object(adapter_vspaero, "analysis_script_text", thick_script):
            yield
    else:
        yield
