# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Run AeroSandbox's documented nonlinear lifting line as a black box.

The geometry and subprocess protocol come from validation.speed. The public
NonlinearLiftingLine API documents CL and CDi separately from profile drag:
https://aerosandbox.readthedocs.io/en/master/autoapi/aerosandbox/aerodynamics/aero_3D/nonlinear_lifting_line/
No external implementation source is read. The default section model stays
active; its physics differ from the linear sections of the other tools.
"""

import json
from pathlib import Path
import time

from validation.speed.run_aerosandbox_case import build_airplane


def main():
    """Read the harness case and write a validated coefficient payload."""
    start = time.perf_counter()
    import aerosandbox as asb

    imported = time.perf_counter()
    spec = json.loads(Path("case.json").read_text(encoding="utf-8"))
    airplane = build_airplane(spec)
    cl, cdi = [], []
    for angle in spec["angles_deg"]:
        analysis = asb.NonlinearLiftingLine(
            airplane=airplane,
            op_point=asb.OperatingPoint(velocity=spec["v_inf_m_s"], alpha=angle),
            spanwise_resolution=spec["mesh"], run_symmetric_if_possible=False)
        result = analysis.run()
        cl.append(float(result["CL"]))
        cdi.append(float(result["CDi"]))
    payload = {"tool": "aerosandbox", "tool_version": str(asb.__version__),
               "case_id": spec["case_id"], "mesh": spec["mesh"],
               "angles_deg": spec["angles_deg"], "CL": cl, "CDi": cdi,
               "elapsed_solve_s": time.perf_counter() - imported,
               "import_s": imported - start,
               "settings": {"analysis": "NonlinearLiftingLine", "section_model": "default"}}
    Path("result.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
