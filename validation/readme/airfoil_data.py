# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Collect public viscous polars through Ventorum-2D and the XFOIL runner."""

from contextlib import contextmanager
from pathlib import Path
import re
import secrets
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import ventorum as vt
from ventorum.aero import xfoil_runner
from ventorum.aero.xfoil_runner import run_xfoil, xfoil_version
from ventorum.airfoil.geometry import AirfoilShape
from ventorum.panel2d.solver import panel_layout
from ventorum.panel2d.viscous import solve_viscous
from ventorum.panel2d.viscous_batch import ViscousCase, solve_viscous_batch


def align_polar(requested, angles, cl, cd, cm):
    """Keep missing polar points as null; never interpolate failed angles."""
    values = {"CL": [], "CD": [], "CM": [], "converged": []}
    for angle in requested:
        hits = np.flatnonzero(np.isclose(angles, angle, rtol=0, atol=1e-7))
        row = [cl[hits[0]], cd[hits[0]], cm[hits[0]]] if len(hits) else [np.nan] * 3
        good = bool(np.all(np.isfinite(row)))
        for key, value in zip(("CL", "CD", "CM"), row):
            values[key].append(float(value) if good else None)
        values["converged"].append(good)
    return values


def valid_point_count(record):
    """Count only converged points with all three finite coefficients."""
    return sum(flag and all(record[k][i] is not None and np.isfinite(record[k][i])
                            for k in ("CL", "CD", "CM"))
               for i, flag in enumerate(record["converged"]))


def airfoil_mesh_counts(shape):
    """Count actual contour panels, including a blunt trailing-edge closure."""
    layout = panel_layout([shape.coords])
    return {"nodes": layout.n_nodes, "panels": layout.n_panels,
            "te_closure_panels": sum(index >= 0 for index in layout.te_panel)}


@contextmanager
def xfoil_temporary_paths():
    """Use short unique names inside the configured temporary root.

    Some XFOIL builds truncate absolute polar filenames to 64 characters.
    The standard temporary-directory context still owns creation and cleanup.
    Only the runner's temporary-directory factory is replaced during its call.
    """
    root = Path(tempfile.gettempdir()).resolve()
    original = tempfile.TemporaryDirectory

    def candidates():
        while True:
            yield secrets.token_hex(2)

    def short_directory(*args, **kwargs):
        with patch.object(tempfile, "_get_candidate_names", candidates):
            created = original(prefix="", dir=root)
        if Path(created.name).resolve().parent != root:
            raise RuntimeError("The XFOIL temporary folder must stay inside its configured root.")
        return created

    with patch.object(xfoil_runner, "tempfile", SimpleNamespace(TemporaryDirectory=short_directory)):
        yield


def collect_airfoils(out, repeats, timeout, panels=160, accuracy_only=False, selected=None):
    """Run NACA 2412 and 0012 at Re 1e6, Mach 0, Ncrit 9, free transition."""
    from validation.readme.run_readme_benchmarks import measure, write_json

    import torch

    angles = list(range(-4, 13))
    names = ("2412", "0012")
    shapes = [AirfoilShape.naca(name, n_points=panels + 1) for name in names]
    cases = [{"airfoil": f"NACA {name}", "Re": 1e6, "mach": 0, "ncrit": 9,
              "xtr": [1.0, 1.0], "angles_deg": angles, "tools": {}} for name in names]
    out.mkdir(parents=True, exist_ok=True)
    rates = []
    try:
        with xfoil_temporary_paths():
            banner = xfoil_version()
        version = re.search(r"\b6\.99\b", banner)
        xversion = version.group() if version else None
    except (OSError, RuntimeError):
        xversion = None

    def sequential():
        return [solve_viscous(shape, angles, Re=1e6, mach=0, ncrit=9, xtr=(1.0, 1.0))
                for shape in shapes]

    batch = [ViscousCase(coordinates=shape, alpha=angle, Re=1e6)
             for shape in shapes for angle in angles]

    def xfoil():
        with xfoil_temporary_paths():
            return [run_xfoil(f"naca {name}", Re=1e6, alpha_start=-4, alpha_end=12, alpha_step=1,
                              mach=0, ncrit=9, xtr_top=1, xtr_bottom=1, n_panels=panels,
                              sweep="from_zero", timeout=timeout) for name in names]

    calls = {"cpu": (sequential, "Ventorum-2D CPU", vt.__version__, False),
             "batch_cpu": (lambda: solve_viscous_batch(batch, device="cpu", dtype="float64"),
                           "Ventorum-2D batch CPU", vt.__version__, False),
             "batch_gpu": (lambda: solve_viscous_batch(batch, device="cuda", dtype="float64"),
                           "Ventorum-2D batch GPU", vt.__version__, True),
             "xfoil": (xfoil, "XFOIL", xversion, False)}
    for name, (call, label, version, use_gpu) in calls.items():
        if selected is not None and name not in selected:
            continue
        print(f"Airfoil polars: {label}", flush=True)
        status = "measured"
        measured, results = None, None
        if use_gpu and not torch.cuda.is_available():
            status = "CUDA unavailable"
        elif name == "xfoil" and not version:
            status = "XFOIL 6.99 unavailable or version not confirmed"
        else:
            try:
                if accuracy_only:
                    results = call()
                    status = "accuracy only"
                else:
                    measured, results = measure(call, repeats, use_gpu=use_gpu)
            except Exception as exc:  # noqa: BLE001 - preserve the failure outside public JSON
                write_json(out / f"{name}_error.json", {"reason": str(exc)})
                status = "failed; see external run log"
        solved = 0
        for i, case in enumerate(cases):
            raw = align_polar(angles, [], [], [], [])
            if results is not None:
                if name == "xfoil":
                    result = results[i]
                    raw = align_polar(angles, np.degrees(result.alpha), result.Cl_data, result.Cd_data, result.Cm_data)
                elif name.startswith("batch"):
                    group = results[i * len(angles):(i + 1) * len(angles)]
                    raw = align_polar(angles, [r.alpha for r in group],
                                      [r.Cl if r.converged else np.nan for r in group],
                                      [r.Cd if r.converged else np.nan for r in group],
                                      [r.Cm if r.converged else np.nan for r in group])
                    raw["residuals"] = [float(r.residual) if np.isfinite(r.residual) else None for r in group]
                else:
                    result = results[i]
                    raw = align_polar(angles, angles, np.where(result.converged, result.Cl, np.nan),
                                      np.where(result.converged, result.Cd, np.nan),
                                      np.where(result.converged, result.Cm, np.nan))
                    raw["residuals"] = [float(r) if np.isfinite(r) else None for r in result.residual]
            raw.update(label=label, version=version, panels=panels, status=status,
                       black_box=name == "xfoil", precision="float64" if name != "xfoil" else "tool default")
            if name == "xfoil":
                raw["panel_count_source"] = "PPAR N input of the existing XFOIL runner"
            else:
                raw.update(airfoil_mesh_counts(shapes[i]))
            solved += valid_point_count(raw)
            case["tools"][name] = raw
        rates.append({"tool": name, "label": label, "version": version, "status": status,
                      "solved": solved, "attempted": len(angles) * len(names), "timing": measured})
        print(f"  {solved}/{len(angles) * len(names)} points converged; {status}", flush=True)
    return {"cases": cases, "throughput": rates,
            "method": "Fixed panel counts, not an equal-accuracy timing comparison. Missing points are null. Two polars per call; XFOIL includes process and file I/O. Batch float64; default solver convergence and work limits."}
