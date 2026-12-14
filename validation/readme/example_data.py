# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Data for the front-page aircraft and the unsteady example benchmarks."""

from pathlib import Path
import runpy

import numpy as np

import ventorum as vt
from ventorum import gpu
from ventorum.geometry.lattice import build_lattice
from validation.readme.family_data import selected_device

ROOT = Path(__file__).absolute().parents[2]


def hero_aircraft():
    """Build a wing and V-tail for an inviscid attached-flow illustration.

    The mirrored wing has semi-span 6 m, root chord 1.8 m, tip chord 1 m,
    and dihedral 6 deg. Its root leading edge is at [0, 0, 0] m.
    The mirrored V-tail has semi-span 2 m along the dihedral line, root
    chord 0.9 m, tip chord 0.5 m, and dihedral 35 deg. Its root leading
    edge is at [4.6, 0, 0.8] m, above the prescribed wing wake.
    Both surfaces use NACA 0012 sections, zero sweep and zero twist.
    Ailerons, inboard flaps and ruddervators deflect by 12 deg. The
    ailerons are antisymmetric. The other controls are symmetric.

    Returns
    -------
    ventorum.Aircraft
        Illustration geometry in m, with control angles in rad. This is
        not a trimmed design or a validation case. Each mirrored surface
        forms one closed body, so no separate tail and fin intersect.
    """
    wing = vt.LiftingSurface(
        name="wing", semi_span=6.0, dihedral=np.radians(6.0), n_panels=20,
        sections=[vt.WingSection(y_frac=0.0, chord=1.8, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=1.0, shape="0012")],
        controls=[
            vt.ControlSurface(name="aileron", eta_start=0.6, eta_end=1.0,
                              hinge_x_c=0.75, deflection=np.radians(12.0), symmetric=False),
            vt.ControlSurface(name="flap", eta_start=0.15, eta_end=0.5,
                              hinge_x_c=0.75, deflection=np.radians(12.0), symmetric=True),
        ])
    tail = vt.LiftingSurface(
        name="v_tail", semi_span=2.0, dihedral=np.radians(35.0), n_panels=10,
        position=np.array([4.6, 0.0, 0.8]),
        sections=[vt.WingSection(y_frac=0.0, chord=0.9, shape="0012"),
                  vt.WingSection(y_frac=1.0, chord=0.5, shape="0012")],
        controls=[vt.ControlSurface(name="ruddervator", eta_start=0.15, eta_end=1.0,
                                    hinge_x_c=0.75, deflection=np.radians(12.0), symmetric=True)])
    return vt.Aircraft(name="V-tail illustration", surfaces=[wing, tail],
                       ref_point=np.array([0.45, 0.0, 0.0]))


def hero_data(n_chord=20, n_panels=None):
    """Solve the same controlled aircraft with VLM and thick panels.

    Parameters
    ----------
    n_chord : int
        Chordwise mesh count [-].
    n_panels : int or None
        Optional spanwise count per semi-span [-], for small regression cases.

    Returns
    -------
    dict
        Mesh coordinates [m], panel pressure coefficients [-], control angles
        [deg] and provenance. VLM pressure differences use the bound-segment
        Kutta-Joukowski force (Katz and Plotkin, 2001, chapter 12).
    """
    aircraft = hero_aircraft()
    if n_panels is not None:
        for surface in aircraft.surfaces:
            surface.n_panels = n_panels
    settings = vt.SolverSettings(solver_type="vlm", n_panels=32, n_chord=n_chord)
    with selected_device("cpu"):
        result = vt.analyze(aircraft, alpha_deg=4, V_inf=35, settings=settings)
    lattice = result.details["lattice"]
    surfaces = []
    gamma = np.asarray(result.details["gamma"], dtype=float)
    V = 35.0  # [m/s]
    # Store the actual bound vortex quads, including control hinge nodes.
    # Each quad also gets its pressure difference from the Kutta-Joukowski
    # force on its bound segment (Katz and Plotkin, 2001):
    # dCp = 2 * Gamma * l / (V * A), with l the bound-segment length [m]
    # and A the quad area [m^2].
    for surface, spanwise in zip(lattice.surfaces, result.spanwise):
        indices = np.flatnonzero(lattice.strip_surface[lattice.panel_strip] == surface.index)
        vertices = []
        loads = []
        dcp = []
        for index in indices:
            strip = lattice.panel_strip[index]
            row = index % lattice.n_chord
            if row + 1 < lattice.n_chord:
                aft_a, aft_b = lattice.a[index + 1], lattice.b[index + 1]
            else:
                aft_a, aft_b = lattice.a_te[index], lattice.b_te[index]
            vertices.append([lattice.a[index].tolist(), lattice.b[index].tolist(),
                             aft_b.tolist(), aft_a.tolist()])
            loads.append(float(spanwise.Cl[strip - surface.strips.start]))
            quad = np.array(vertices[-1])
            area = 0.5 * np.linalg.norm(np.cross(quad[2] - quad[0], quad[3] - quad[1]))
            bound = np.linalg.norm(quad[1] - quad[0])
            dcp.append(float(2.0 * gamma[index] * bound / (V * area)))
        surfaces.append({"name": surface.name, "vertices_m": np.round(vertices, 6).tolist(),
                         "section_cl": loads, "panel_dcp": np.round(dcp, 6).tolist(),
                         "span_m": spanwise.y.tolist(), "load_N_per_m": spanwise.local_lift.tolist()})
    settings = vt.SolverSettings(solver_type="panel3d", n_panels=32, n_chord=n_chord)
    try:
        with selected_device("gpu" if gpu.available() else "cpu", "float64"):
            panel_result = vt.analyze(aircraft, alpha_deg=4, V_inf=V, settings=settings)
    except ValueError as exc:
        if not str(exc).startswith("3D panel surfaces "):
            raise
        # Keep the solver's geometric refusal. Never publish an unchecked Cp.
        panel_data = {"solver": "Ventorum-3DP", "surfaces": [], "panels": 0,
                      "converged": False, "status": "unavailable: intersecting closed surfaces",
                      "notes": [str(exc)]}
    else:
        mesh = panel_result.details["mesh"]
        if mesh.half:
            raise ValueError("The asymmetric controls require a full aircraft mesh.")
        panel_surfaces = []
        for index, surface in enumerate(aircraft.surfaces):
            mask = mesh.component == index
            panel_surfaces.append({
                "name": surface.name,
                "vertices_m": np.round(mesh.nodes[mesh.panels[mask]], 6).tolist(),
                "panel_cp": np.round(panel_result.details["cp"][mask], 6).tolist(),
            })
        panel_data = {"solver": "Ventorum-3DP", "surfaces": panel_surfaces,
                      "panels": len(mesh.panels), "converged": bool(panel_result.converged),
                      "device": panel_result.details["dispatch"]["device"],
                      "notes": panel_result.details["notes"]}
    return {"source": "validation/readme/example_data.py:hero_aircraft",
            "case": "Dihedral wing and mirrored V-tail", "solver": "Ventorum-VLM", "alpha_deg": 4,
            "V_inf_m_s": V, "n_chord": n_chord, "bound_panels": len(lattice.a),
            "section_shape": "NACA 0012", "control_edges": "sealed transitions",
            "geometry": [{"name": s.name, "semi_span_m": s.semi_span,
                          "root_position_m": s.position.tolist(), "dihedral_deg": float(np.degrees(s.dihedral)),
                          "root_chord_m": s.sections[0].chord, "tip_chord_m": s.sections[-1].chord,
                          "is_symmetric": s.is_symmetric} for s in aircraft.surfaces],
            "surfaces": surfaces, "controls": [
                {"name": c.name, "deflection_deg": float(np.degrees(c.deflection)),
                 "symmetric": c.symmetric, "eta_start": c.eta_start, "eta_end": c.eta_end,
                 "hinge_x_c": c.hinge_x_c}
                for s in aircraft.surfaces for c in s.controls],
            "totals": {k: float(getattr(result.totals, k)) for k in ("CL", "CDi", "Cm")},
            "converged": bool(result.converged), "panel3d": panel_data}


def gust_wing():
    """Build a tapered, swept wing for the gust animation.

    The mirrored wing has semi-span 3 m, root chord 1.4 m, tip chord
    0.56 m (taper ratio 0.4) and leading-edge sweep 20 deg. It has no
    twist, no dihedral and no control surface. The root leading edge is
    at [0, 0, 0] m.

    Returns
    -------
    ventorum.Aircraft
        Illustration geometry in m with reference values computed. This is
        not a validation case.
    """
    wing = vt.LiftingSurface(
        name="tapered_wing", semi_span=3.0, sweep_le=np.radians(20.0),
        sections=[vt.WingSection(y_frac=0.0, chord=1.4),
                  vt.WingSection(y_frac=1.0, chord=0.56)])
    aircraft = vt.Aircraft(name="tapered gust wing", surfaces=[wing],
                           ref_point=np.array([0.5, 0.0, 0.0]))
    aircraft.compute_reference_values()
    return aircraft


def wake_data(frame_steps=None):
    """Collect public final-step snapshots of a wing in a vertical gust.

    Parameters
    ----------
    frame_steps : sequence of int or None
        Positive final steps [-] for each snapshot. None selects 48 frames.

    Returns
    -------
    dict
        Rounded wake nodes [m], ring indices [-], wake rows [-],
        circulation [m^2/s], time [s], lift coefficient [-] and the gust
        velocity [m/s] along the free-stream line through the origin. Each
        snapshot comes from a complete public time_response call. The gust
        samples come from the same gust callable. No timing or wake
        reconstruction is used.
    """
    from ventorum.unsteady.rings import build_ring_lattice

    aircraft = gust_wing()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=6, n_chord=8, chord_spacing="uniform")
    alpha = np.radians(3.0)
    condition = vt.FlightCondition(V_inf=25.0, rho=1.225, alpha=alpha)
    amplitude, length = 2.0, 6.0
    gust = vt.one_minus_cosine(amplitude=amplitude, length=length, direction="vertical", x_front=0.0)
    probe = vt.one_minus_cosine(amplitude=amplitude, length=length, direction="vertical", x_front=0.0,
                                V_inf=condition.V_inf, condition=condition)
    # Gust samples on the free-stream line through the origin, x aft, z up.
    stream = np.array([np.cos(alpha), 0.0, np.sin(alpha)])
    normal = np.array([-np.sin(alpha), 0.0, np.cos(alpha)])
    distance = np.linspace(-4.0, 16.0, 201)
    line = distance[:, None] * stream
    steps = list(range(2, 97, 2)) if frame_steps is None else list(frame_steps)
    frames = []
    with selected_device("cpu"):
        lattice = build_lattice(aircraft, settings, n_chord=8)
        bound = build_ring_lattice(lattice).corners
        for step in steps:
            result = vt.time_response(aircraft, condition, settings, n_steps=step,
                                      gust=gust, store="strengths")
            # Shared nodes keep the JSON compact. Rounding is for display only.
            corners = np.round(result.wake_corners.reshape(-1, 4, 3), 5)
            nodes, indices = np.unique(corners.reshape(-1, 3), axis=0, return_inverse=True)
            time = float(result.time[-1])
            velocity = np.asarray(probe(line, time)) @ normal
            frames.append({"step": step, "time_s": time,
                           "nodes_m": nodes.tolist(), "rings": indices.reshape(-1, 4).tolist(),
                           "rows": int(result.gamma_wake.shape[0]),
                           "gamma_m2_s": np.round(result.gamma_wake.ravel(), 5).tolist(),
                           "gust_w_m_s": np.round(velocity, 5).tolist(),
                           "CL": float(result.CL[-1])})
    span = 2.0 * aircraft.surfaces[0].semi_span
    return {"source": "validation/readme/example_data.py", "case": "1-cosine vertical gust",
            "solver": "Ventorum-VLM unsteady vortex rings", "wake_model": "prescribed; no roll-up",
            "wing": {"span_m": span, "aspect_ratio": round(span ** 2 / aircraft.S_ref, 3),
                     "taper_ratio": 0.4, "sweep_le_deg": 20.0},
            "alpha_deg": 3.0, "V_inf_m_s": condition.V_inf, "gust_amplitude_m_s": amplitude,
            "gust_length_m": length, "gust_line_m": np.round(distance, 5).tolist(),
            "axes": "geometry: x aft, y right, z up; wake rows newest first",
            "n_chord": 8, "n_strips": lattice.n_strips,
            "dt_s": result.dt, "bound_vertices_m": np.round(bound, 5).tolist(),
            "coordinate_decimals": 5, "frames": frames}


def unsteady_benchmarks(quick, repeats, out):
    """Compare complete gust and free-flight histories on CPU and GPU."""
    from validation.readme.run_readme_benchmarks import measure, write_json

    examples = runpy.run_path(str(ROOT / "examples/15_free_flight.py"))
    aircraft = examples["_build_aircraft"]()
    settings = vt.SolverSettings(solver_type="vlm", n_panels=4 if quick else 12,
                                 n_chord=8, chord_spacing="uniform")
    condition = vt.FlightCondition(V_inf=examples["V_INF"], alpha=examples["ALPHA"])
    steps = 64 if quick else examples["N_STEPS"]
    # The CPU probe supplies exactly the same trim force to both devices.
    with selected_device("cpu"):
        probe = vt.free_flight(aircraft, condition, settings, mass=examples["MASS"],
                              inertia=examples["INERTIA"], dofs=(), n_steps=1)
    force, moment = -probe.steady_force_imbalance_body, -probe.steady_moment_imbalance_body
    calls = {
        "gust response": lambda: vt.time_response(
            aircraft, condition, settings, n_steps=steps,
            gust=vt.one_minus_cosine(amplitude=2.0, length=6.0, direction="vertical", x_front=0.0)),
        "free flight": lambda: vt.free_flight(
            aircraft, condition, settings, mass=examples["MASS"], inertia=examples["INERTIA"],
            dofs=("z", "pitch"), n_steps=steps, thrust=lambda t: (force, moment),
            controls={"elevator": examples["_doublet"]}),
    }
    records = []
    for name, call in calls.items():
        print(f"Unsteady: {name}", flush=True)
        record = {"case": name, "source": "examples/15_free_flight.py", "steps": steps,
                  "n_panels": settings.n_panels, "n_chord": settings.n_chord,
                  "cpu": None, "gpu": None, "gpu_status": "CUDA or Warp unavailable",
                  "precision": "float64", "histories": {}}
        reference = None
        for execution in ("cpu", "gpu"):
            if execution == "gpu" and not gpu.available():
                continue
            try:
                def checked_call(call=call):
                    result = call()
                    if result.n_steps != steps:
                        raise RuntimeError("The history ended early.")
                    if hasattr(result, "residuals") and (
                            not np.all(np.isfinite(result.residuals)) or np.max(result.residuals) > 1e-10):
                        raise RuntimeError("A free-flight coupling step did not converge.")
                    values = np.column_stack([getattr(result, k) for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
                    if not np.all(np.isfinite(values)):
                        raise RuntimeError("Non-finite unsteady output.")
                    return result

                with selected_device(execution):
                    timing, result = measure(checked_call, repeats, use_gpu=execution == "gpu")
                values = np.column_stack([getattr(result, k) for k in ("CL", "CD", "CY", "Cl", "Cm", "Cn")])
                if execution == "cpu":
                    reference = values
                elif result.device != "gpu":
                    record["gpu_status"] = "CPU fallback; GPU timing withheld"
                    continue
                elif reference is None:
                    record["gpu_status"] = "CPU reference unavailable; timing withheld"
                    continue
                else:
                    # Float64 histories: the devices sum in a different order, and the
                    # march carries the round-off from step to step.
                    bounds = 1e-10 * np.maximum(np.max(np.abs(reference), axis=0), 1e-14) + 1e-12
                    if not np.all(np.abs(values - reference) <= bounds):
                        record["gpu_status"] = "History parity failed; GPU timing withheld"
                        record["max_abs_difference"] = float(np.max(np.abs(values - reference)))
                        write_json(out / (name.replace(" ", "_") + "_parity.json"),
                                   {"coefficient_order": ["CL", "CD", "CY", "Cl", "Cm", "Cn"],
                                    "cpu": reference.tolist(), "gpu": values.tolist(),
                                    "absolute_bounds": bounds.tolist()})
                        continue
                    record["gpu_status"] = "measured"
                record[execution] = timing
                history = {"time_s": result.time.tolist(), "CL": result.CL.tolist(), "Cm": result.Cm.tolist()}
                if name == "free flight":
                    history.update(pitch_rad=result.pitch.tolist(), z_m=result.z.tolist())
                record["histories"][execution] = history
            except Exception as exc:  # noqa: BLE001 - no failed timing becomes a bar
                out.mkdir(parents=True, exist_ok=True)
                write_json(out / f"{name.replace(' ', '_')}_{execution}_error.json", {"reason": str(exc)})
                record[execution + "_status"] = "failed; see external run log"
        records.append(record)
    return records
