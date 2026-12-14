# Author: Manuel Alejandro Rodriguez Diaz, PhD
"""Render front-page figures from public JSON, without solvers or a network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap, Normalize
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

ROOT = Path(__file__).absolute().parents[2]
ASSETS = ROOT / "docs/_static/readme"
INK = "#0B4F8A"
BLUE = "#3A92D3"
SKY = "#88C8F0"
PALE = "#E3F4FE"
TEAL = "#458887"
MUTED = "#516878"
COLORS = {"ventorum": INK, "avl": "#667785", "vspaero": "#458887",
          "aerosandbox": "#9AA9B5", "machupx": "#345D70"}
STYLES = {"ventorum": ("o", "-"), "avl": ("s", "--"), "vspaero": ("^", "-."),
          "aerosandbox": ("D", ":"), "machupx": ("x", "--")}


def ranked_tools(entries):
    """Return only measured, converged tools with an observed version."""
    return [(name, entry) for name, entry in entries.items()
            if entry.get("ok") and entry.get("converged") and entry.get("version")
            and entry.get("median_s") is not None and entry["median_s"] > 0]


def throughput(entry):
    """Return solved conditions per second, or None without a valid time."""
    seconds = entry.get("median_s")
    return len(entry["angles_deg"]) / seconds if seconds and seconds > 0 else None


def difference_percent(values, reference):
    """Return differences [% of the reference peak], including zero crossings."""
    reference = np.asarray(reference, dtype=float)
    scale = max(float(np.max(np.abs(reference))), 1e-14)
    return 100 * (np.asarray(values, dtype=float) - reference) / scale


def machine_line(data):
    """Format public hardware model names and software versions."""
    machine = data["machine"]
    cpu = machine["cpu_model"].replace("(R)", "").replace("(TM)", "")
    return (f"{cpu} | {machine['logical_cores']} logical cores | "
            f"{machine['os']} | Python {machine['python']} | Ventorum {machine['ventorum']}")


def frame(title, subtitle, *, height=7, rows=1, columns=2, bottom=0.20, top=0.75):
    """Create the shared white canvas and navy typography."""
    fig, axes = plt.subplots(rows, columns, figsize=(16, height), squeeze=False)
    fig.subplots_adjust(left=0.08, right=0.96, bottom=bottom, top=top, wspace=0.28, hspace=0.6)
    fig.text(0.05, 0.955, "V E N T O R U M   /   C O M P U T A T I O N A L  A E R O D Y N A M I C S",
             fontsize=9, color=INK, weight="bold", va="top")
    fig.text(0.05, 0.89, title, fontsize=23, color=INK, weight="bold", va="top")
    fig.text(0.05, 0.82, subtitle, fontsize=11, color=MUTED, va="top")
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#BCCEDB")
        ax.tick_params(colors=MUTED, labelsize=10)
        ax.grid(color=PALE, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def footer(fig, data, lines):
    """Add the method and public machine record below the plots."""
    for i, line in enumerate(lines):
        fig.text(0.05, 0.04 + 0.034 * (len(lines) - i), line, fontsize=9, color=MUTED)
    fig.text(0.05, 0.025, machine_line(data), fontsize=8.5, color=MUTED)


def status_line(data):
    """Describe the measurement state from its data flag."""
    if data["provisional"]:
        return "PROVISIONAL PIPELINE RUN | Shared machine; these timings do not establish a speed advantage."
    return f"Warm-call medians of {data['repeats']} repeats on a quiet machine. Small differences can be noise."


def comparison_figure(data):
    case = data["cases"][0]
    fig, axes = frame("Lift and induced drag of a rectangular wing, AR 8",
                      "Ventorum-VLM and black-box vortex-lattice tools | free air | induced drag only",
                      height=9, rows=2, top=0.73, bottom=0.22)
    plotted = []
    baseline = case["tools"].get("avl", {})
    for name in ("avl", "aerosandbox", "vspaero", "ventorum"):
        entry = case["tools"].get(name, {})
        if not entry.get("ok") or not entry.get("version"):
            continue
        label = f"{entry['label']} {entry['version']}"
        if name == "ventorum":
            label = f"Ventorum-VLM {entry['version']}"
        elif name == "vspaero":
            label = f"VSPAERO / {entry['version']}"
        label += " *" if not entry["converged"] else ""
        marker, line = STYLES[name]
        style = dict(color=COLORS[name], linewidth=1.7, marker=marker, markersize=5,
                     linestyle=line, label=label, markerfacecolor="white")
        for col, coefficient in enumerate(("CL", "CDi")):
            axes[0, col].plot(entry["angles_deg"], entry[coefficient], **style)
            if baseline.get("ok"):
                # Harness sweeps share exactly the same angle list.
                if entry["angles_deg"] != baseline["angles_deg"]:
                    raise ValueError("The AVL difference needs matched angles.")
                axes[1, col].plot(entry["angles_deg"],
                                  difference_percent(entry[coefficient], baseline[coefficient]), **style)
        plotted.append(name)
    for col, coefficient in enumerate(("CL", "CDi")):
        axes[0, col].set(xlabel="Angle of attack [deg]", ylabel=f"{coefficient} [-]")
        axes[1, col].set(xlabel="Angle of attack [deg]", ylabel=f"Difference from AVL in {coefficient} [%]")
        axes[1, col].axhline(0, color=MUTED, linewidth=0.7)
    axes[0, 0].legend(frameon=False, fontsize=9)
    missing = "; ".join(f"{case['tools'][n]['label']}: {case['tools'][n]['status']}"
                        for n in ("avl", "vspaero", "aerosandbox", "ventorum")
                        if n in case["tools"] and n not in plotted)
    footer(fig, data, [
        "Differences use the peak absolute AVL coefficient over the sweep; no division by a zero-lift point.",
        "* Spanwise refinement did not pass 0.5%. Agreement between tools is not experimental validation.",
        missing or "All four VLM tools produced coefficients. Wake models and chordwise meshes differ."])
    return fig


def bars(ax, labels, values, colors, *, xlabel="Wall time [s]", value_labels=None):
    """Draw labelled horizontal bars on a linear axis."""
    positions = np.arange(len(labels))
    artists = ax.barh(positions, values, color=colors, height=0.56)
    ax.set_yticks(positions, labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=10, color=MUTED)
    ax.set_xlim(0, max(values, default=1.0) * 1.65)
    ax.bar_label(artists, labels=value_labels or [f"{v:.4g} s" for v in values],
                 padding=6, fontsize=9, color=INK)
    ax.grid(axis="y", visible=False)


def readable(value):
    """Format a positive number with three significant digits and no exponent."""
    if value >= 100:
        return f"{value:,.0f}"
    return f"{value:.3g}"


def throughput_figure(data):
    count = len(next(iter(data["cases"][0]["tools"].values()))["angles_deg"])
    fig, axes = frame("Solved flight conditions per second, by solver family",
                      f"Higher is better | rectangular wing | {count} angles per sweep | each tool at its passing spanwise mesh",
                      height=12, rows=3, columns=1, top=0.75, bottom=0.27)
    fig.subplots_adjust(left=0.25, hspace=0.75)
    family_labels = {"llt": "VENTORUM-LLT / LIFTING LINE", "vlm": "VENTORUM-VLM / VORTEX LATTICE",
                     "3dp": "VENTORUM-3DP / THICK SURFACE PANELS"}
    for ax, group in zip(axes.flat, data["families"]):
        case = group["cases"][0]
        entries = ranked_tools(case["tools"])
        reference = next((e for n, e in entries if e["label"].startswith("Ventorum")
                          and "CPU" in e["label"]), None)
        labels, values, colors, annotations = [], [], [], []
        for name, entry in entries:
            labels.append(f"{entry['label']} {entry['version']}  [mesh {entry['mesh']}]")
            rate = throughput(entry)
            values.append(rate)
            colors.append(BLUE if name.endswith("_gpu") else INK if entry["label"].startswith("Ventorum")
                          else COLORS.get(name, MUTED))
            ratio = entry["median_s"] / reference["median_s"] if reference else None
            suffix = (f" | {readable(ratio)} x" if ratio is not None
                      and not entry["label"].startswith("Ventorum") else "")
            annotations.append(f"{readable(rate)} cases/s | {entry['median_s']:.3g} s{suffix}")
        bars(ax, labels, values, colors, xlabel="Solved conditions [cases/s]", value_labels=annotations)
        ax.set_title(family_labels[group["family"]], loc="left", color=INK, fontsize=11, weight="bold")
        omitted = [f"{e['label']}: {e['status']}" for n, e in case["tools"].items()
                   if n not in {name for name, _ in entries}]
        if omitted:
            summary = "; ".join(omitted).replace("Ventorum-", "").replace("; see external run log", "")
            ax.text(0, -0.39, "\n".join(textwrap.wrap(summary, 112)), transform=ax.transAxes,
                    color=MUTED, fontsize=8, va="top")
    footer(fig, data, [
        status_line(data),
        "External labels: tool time / first Ventorum CPU time in that family [x]. CPU and GPU: float64; verified dispatch.",
        "Only converged, successfully timed tools appear. Failed runs, mesh limits and skips remain in the JSON.",
        f"GPU: {data['machine']['gpu_model'] or 'unavailable'}. Ventorum VLM/3DP: 4 chordwise panels; AeroSandbox VLM: 10."])
    # Detailed exclusions are stored in the data; keep the visible summary compact.
    fig.text(0.25, 0.78, "Span mesh changes in both CL and CDi < 0.5%; fixed chordwise settings.", color=MUTED, fontsize=9)
    return fig


def benchmark_figure(data):
    fig, axes = frame("CPU and GPU across workload sizes and flight histories",
                      "Ventorum-VLM | identical cases and meshes on each device | warm calls | linear time axes",
                      height=8.4, columns=2, top=0.70, bottom=0.29)
    fig.subplots_adjust(left=0.16, wspace=0.8)
    labels, values, colors = [], [], []
    for item in data.get("devices", []):
        for backend in ("cpu", "gpu"):
            if item.get(backend):
                labels.append(f"{item['case']} / {backend.upper()}\n"
                              f"{item['total_panels']} panels, {item['cases']} case{'' if item['cases'] == 1 else 's'}")
                values.append(item[backend]["median_s"])
                colors.append(INK if backend == "cpu" else BLUE)
    bars(axes[0, 0], labels, values, colors)
    axes[0, 0].set_title("STEADY SOLVES\nCPU float64 / GPU float32", color=INK, fontsize=12, pad=16)
    labels, values, colors = [], [], []
    missing = []
    for item in data.get("unsteady", []):
        for backend in ("cpu", "gpu"):
            if item.get(backend):
                labels.append(f"{item['case']} / {backend.upper()}\n{item['steps']} time steps")
                values.append(item[backend]["median_s"])
                colors.append(INK if backend == "cpu" else BLUE)
            else:
                missing.append(f"{item['case']} {backend.upper()}: {item.get(backend + '_status', 'unavailable')}")
    bars(axes[0, 1], labels, values, colors)
    axes[0, 1].set_title("GUST AND FREE FLIGHT\nWing-tail example; float64", color=INK, fontsize=12, pad=16)
    footer(fig, data, [
        status_line(data), "GPU: " + (data["machine"]["gpu_model"] or "unavailable") + " | torch " + data["machine"]["torch"],
        "Steady: CL, CDi and Cm parity checked. Histories: all six force and moment coefficients checked.",
        *textwrap.wrap("; ".join(missing) or "Both histories use a prescribed wake; CPU and GPU run the same motion and forcing.", 155)])
    return fig


def hero_figure(data):
    """Show available solved meshes with independent pressure scales."""
    fig = plt.figure(figsize=(16, 6), facecolor="white")
    models = [(data, "panel_dcp", "Panel pressure difference, ΔCp [-]")]
    if data["panel3d"]["converged"]:
        models.append((data["panel3d"], "panel_cp", "Surface pressure coefficient, Cp [-]"))
    points = np.concatenate([s["vertices_m"] for model, _, _ in models
                             for s in model["surfaces"]]).reshape(-1, 3)[:, [1, 0, 2]]
    low, high = points.min(axis=0) - [0.2, 0.25, 0.3], points.max(axis=0) + [0.2, 0.25, 0.3]
    width = 1 / len(models)
    for column, (model, key, label) in enumerate(models):
        left = width * column
        fig.text(left + 0.055, 0.91, model["solver"], color=INK, weight="bold", fontsize=14)
        ax = fig.add_axes([left, 0.23 if len(models) == 1 else 0.16, width, 0.72], projection="3d")
        # Exchange x and y for the display only. The data retain SI axes.
        vertices = np.concatenate([s["vertices_m"] for s in model["surfaces"]])[..., [1, 0, 2]]
        values = np.concatenate([s[key] for s in model["surfaces"]])
        if key == "panel_cp":
            # Draw the panels that face the camera side (the upper surface).
            # Matplotlib does not sort hidden faces of a closed surface.
            normal = np.cross(vertices[:, 2] - vertices[:, 0], vertices[:, 3] - vertices[:, 1])
            up = normal[:, 2] > 0.0
            upper = up if values[up].mean() < values[~up].mean() else ~up
            vertices, values = vertices[upper], values[upper]
        limits = np.percentile(values, [2, 98])
        norm = Normalize(*limits, clip=True)
        colors = [PALE, SKY, BLUE, INK] if column == 0 else [INK, BLUE, SKY, PALE]
        cmap = LinearSegmentedColormap.from_list("ventorum_pressure", colors)
        ax.add_collection3d(Poly3DCollection(
            vertices, facecolors=cmap(norm(values)),
            edgecolors="#9FC3DD" if key == "panel_dcp" else "none",
            linewidths=0.15, clip_on=False))
        ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        ax.set_box_aspect(high - low, zoom=2.1 if len(models) == 1 else 1.8)
        ax.view_init(elev=35, azim=-62)
        ax.set_axis_off()
        cax = fig.add_axes([left + width / 2 - 0.14, 0.13, 0.28, 0.017])
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                          orientation="horizontal", extend="both", ticks=np.linspace(*limits, 3))
        cb.set_label(label, color=MUTED, fontsize=10)
        cb.ax.tick_params(labelsize=9, colors=MUTED)
        cb.outline.set_visible(False)
    fig.text(0.5, 0.025, "Inviscid, attached flow | colour limits: 2nd to 98th percentiles",
             ha="center", color=MUTED, fontsize=9)
    return fig


VIEW = (15.0, -20.0)


def wind_axes(points, alpha_deg):
    """Rotate geometry points [m] (x aft, z up) into wind axes [m].

    The wind x axis is along the free stream and the wind z axis is normal
    to it, upward. Returns the plot order (y, x, z) for the 3D views.
    """
    alpha = np.radians(alpha_deg)
    points = np.asarray(points, dtype=float)
    x = points[..., 0] * np.cos(alpha) + points[..., 2] * np.sin(alpha)
    z = -points[..., 0] * np.sin(alpha) + points[..., 2] * np.cos(alpha)
    return np.stack([points[..., 1], x, z], axis=-1)


def shed_strength(frame):
    """Return the shed spanwise vortex strength [m^2/s] of each wake ring.

    Wake rows are newest first. The downstream edge of ring row i carries
    gamma[i] - gamma[i + 1]; the oldest row carries the starting vortex.
    A positive value is shed while the circulation of the wing increases.
    """
    gamma = np.asarray(frame["gamma_m2_s"], dtype=float).reshape(frame["rows"], -1)
    older = np.vstack([gamma[1:], np.zeros((1, gamma.shape[1]))])
    return (gamma - older).ravel()


def wake_animation(data):
    """Render stored ring snapshots and a linear lift history without a solve."""
    fig = plt.figure(figsize=(12, 5.2), facecolor="white")
    fig.text(0.04, 0.92, "G U S T   R E S P O N S E", color=INK, weight="bold", fontsize=12)
    fig.text(0.04, 0.87, "Ventorum-VLM / unsteady vortex rings / wind axes", color=MUTED, fontsize=10)
    ax = fig.add_axes([0, 0.08, 0.79, 0.78], projection="3d")
    alpha = data["alpha_deg"]
    bound = wind_axes(data["bound_vertices_m"], alpha)
    ax.add_collection3d(Poly3DCollection(bound, facecolors=SKY, edgecolors=INK, linewidths=0.45, clip_on=False))
    frames = data["frames"]
    shed = [shed_strength(f) for f in frames]
    # The starting vortex (oldest row) saturates the colour scale; leave it out of the limit.
    inner = np.concatenate([s[:-len(s) // f["rows"]] for s, f in zip(shed, frames) if f["rows"] > 1])
    limit = float(np.percentile(np.abs(inner), 98)) or 1.0
    norm = Normalize(-limit, limit)
    cmap = LinearSegmentedColormap.from_list("ventorum_shed", [TEAL, "#A9D3D2", PALE, SKY, INK])
    wake = Poly3DCollection([], linewidths=0.35, clip_on=False)
    ax.add_collection3d(wake)
    points = np.concatenate([wind_axes(f["nodes_m"], alpha) for f in frames])
    low = np.minimum(points.min(axis=0), bound.reshape(-1, 3).min(axis=0))
    high = np.maximum(points.max(axis=0), bound.reshape(-1, 3).max(axis=0))
    # The gust profile is drawn in the symmetry plane above the wake, 1 m high at the peak,
    # so that its streamwise position lines up with the wing and the wake in the view.
    line = np.asarray(data["gust_line_m"], dtype=float)
    side = 0.0
    lift_off = high[2] + 0.6
    gust_scale = 1.0 / data["gust_amplitude_m_s"]
    # Show the gust from upstream of the wing to the end of the wake.
    keep = line <= high[1] + 0.5
    line = line[keep]
    low[1] = min(low[1], line[0])
    high[2] = lift_off + 1.0
    low -= [0.2, 0.2, 0.3]
    high += [0.2, 0.2, 0.3]
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    ax.set_box_aspect(high - low, zoom=1.65)
    ax.view_init(elev=VIEW[0], azim=VIEW[1])
    ax.set_axis_off()
    gust_fill = Poly3DCollection([], facecolors=(*matplotlib.colors.to_rgb(BLUE), 0.16),
                                 edgecolors="none", clip_on=False)
    ax.add_collection3d(gust_fill)
    gust_line, = ax.plot([], [], [], color=BLUE, linewidth=1.4, clip_on=False)
    gust_label = ax.text(side, 0.0, lift_off + 1.2, "", color=BLUE, fontsize=9, ha="center")
    trace = fig.add_axes([0.79, 0.43, 0.17, 0.22])
    times = np.array([f["time_s"] for f in frames])
    lift = np.array([f["CL"] for f in frames])
    trace.plot(times, lift, color=PALE, linewidth=2)
    history, = trace.plot([], [], color=INK, linewidth=1.7)
    marker, = trace.plot([], [], "o", color=BLUE, markersize=5)
    trace.set(xlabel="Time [s]", ylabel="CL [-]", xlim=(0, times[-1]), ylim=(0, lift.max() * 1.15))
    trace.spines[["top", "right"]].set_visible(False)
    trace.tick_params(labelsize=8, colors=MUTED)
    trace.grid(color=PALE)
    stamp = fig.text(0.79, 0.73, "", fontsize=14, color=INK)
    cax = fig.add_axes([0.79, 0.23, 0.17, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal",
                      extend="both")
    cb.set_label("Shed vortex strength [m²/s]\n+ lift rising / - lift falling", color=MUTED, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    cb.outline.set_visible(False)
    fig.text(0.04, 0.045, "Inviscid, attached flow | prescribed wake, no roll-up | gust profile not to scale "
             "| playback slowed", color=MUTED, fontsize=9)

    def draw(index):
        frame = frames[index]
        vertices = wind_axes(np.asarray(frame["nodes_m"])[frame["rings"]], alpha)
        colors = cmap(norm(shed[index]))
        wake.set_verts(vertices)
        colors[:, 3] = 0.85
        wake.set_facecolors(colors)
        edges = colors.copy()
        edges[:, :3] = 0.6 * edges[:, :3] + 0.4 * np.array(matplotlib.colors.to_rgb(SKY))
        edges[:, 3] = 0.6
        wake.set_edgecolors(edges)
        w = np.asarray(frame["gust_w_m_s"], dtype=float)[keep] * gust_scale
        inside = np.flatnonzero(w > 1e-6)
        if inside.size == 0:
            gust_fill.set_verts([])
            gust_line.set_data_3d([], [], [])
            gust_label.set_text("")
            history.set_data(times[:index + 1], lift[:index + 1])
            marker.set_data(times[index:index + 1], lift[index:index + 1])
            stamp.set_text(f"t = {frame['time_s']:.3f} s")
            return wake, gust_fill, gust_line, history, marker, stamp
        span = slice(max(inside[0] - 1, 0), min(inside[-1] + 2, w.size))
        outline = np.column_stack([np.full(w[span].size, side), line[span], lift_off + w[span]])
        base = outline[::-1].copy()
        base[:, 2] = lift_off
        gust_fill.set_verts([np.vstack([outline, base])])
        gust_line.set_data_3d(outline[:, 0], outline[:, 1], outline[:, 2])
        peak = int(np.argmax(w))
        gust_label.set_position((side, line[peak] if w[peak] > 0.3 else line[span][len(line[span]) // 2]))
        gust_label.set_3d_properties(lift_off + 1.2, None)
        gust_label.set_text(f"upward gust, {data['gust_amplitude_m_s']:g} m/s peak")
        history.set_data(times[:index + 1], lift[:index + 1])
        marker.set_data(times[index:index + 1], lift[index:index + 1])
        stamp.set_text(f"t = {frame['time_s']:.3f} s")
        return wake, gust_fill, gust_line, history, marker, stamp

    animation = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / 12, blit=False)
    return fig, animation


def airfoil_figure(data):
    timed = [r for r in data.get("throughput", []) if r["timing"] and r["solved"]]
    show_rate = bool(data.get("throughput_published", True)) and bool(timed)
    fig, axes = frame("Viscous airfoil polars: Ventorum-2D and XFOIL 6.99",
                      "NACA 2412 and NACA 0012 | Re 1e6 | Mach 0 | Ncrit 9 | free transition",
                      height=12.8 if show_rate else 9.6, rows=3 if show_rate else 2, columns=3,
                      top=0.76 if show_rate else 0.72, bottom=0.20 if show_rate else 0.22)
    fig.subplots_adjust(hspace=0.75 if show_rate else 0.45, wspace=0.32)
    failed = []
    for index, case in enumerate(data["cases"]):
        angles = case["angles_deg"]
        for name in ("cpu", "xfoil"):
            entry = case["tools"][name]
            values = [entry[k] for k in ("CL", "CD", "CM")]
            label = f"{case['airfoil']} / {'Ventorum' if name == 'cpu' else 'XFOIL'}"
            style = dict(color=INK if name == "cpu" else "#458887", linestyle="-" if index == 0 else "--",
                         marker="o" if name == "cpu" else "s", markerfacecolor="white",
                         markersize=4, linewidth=1.5, label=label)
            for col, row in enumerate(values):
                y = np.array([np.nan if v is None else v for v in row])
                axes[0, col].plot(angles, y, **style)
            bad = [a for a, ok in zip(angles, entry["converged"]) if not ok]
            if bad:
                failed.append(f"{label}: {', '.join(map(str, bad))} deg")
                # Marker rows retain failed points without inventing a coefficient.
                for ax in axes[0]:
                    ax.plot(bad, [0.03 + 0.05 * (2 * index + (name == "xfoil"))] * len(bad),
                            transform=ax.get_xaxis_transform(), linestyle="", marker="x",
                            color=style["color"], markersize=7)
        for col, key in enumerate(("CL", "CD", "CM")):
            cpu = np.array([np.nan if v is None else v for v in case["tools"]["cpu"][key]])
            xfoil = np.array([np.nan if v is None else v for v in case["tools"]["xfoil"][key]])
            axes[1, col].plot(angles, cpu - xfoil, color=INK if index == 0 else BLUE,
                              marker="o" if index == 0 else "s", markersize=4,
                              linestyle="-" if index == 0 else "--", label=case["airfoil"])
            axes[1, col].axhline(0, color=MUTED, linewidth=0.7)
    for col, key in enumerate(("CL", "CD", "CM")):
        axes[0, col].set(xlabel="Angle of attack [deg]", ylabel=f"{key} [-]")
        axes[1, col].set(xlabel="Angle of attack [deg]", ylabel=f"Ventorum minus XFOIL, {key} [-]")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[1, 0].legend(frameon=False, fontsize=9)
    panels = data["cases"][0]["tools"]
    lines = [f"Ventorum: {panels['cpu']['panels']} panels. XFOIL: PPAR N = {panels['xfoil']['panels']}.",
             "Crosses at the bottom of coefficient panels mark missing points. Lines break at failed points; no interpolation."]
    if show_rate:
        for ax in axes[2]:
            ax.remove()
        rate_ax = fig.add_axes([0.25, 0.25, 0.69, 0.13])
        rate_ax.spines[["top", "right"]].set_visible(False)
        values = [r["solved"] / r["timing"]["median_s"] for r in timed]
        annotations = [f"{v:.3g} points/s | {r['timing']['median_s']:.3g} s | {r['solved']}/{r['attempted']} converged"
                       for r, v in zip(timed, values)]
        bars(rate_ax, [r["label"] for r in timed], values,
             [BLUE if "gpu" in r["tool"] else INK if r["tool"] != "xfoil" else "#458887" for r in timed],
             xlabel="Converged polar points [points/s]", value_labels=annotations)
        lines = [
            "PROVISIONAL PIPELINE RUN | Shared machine; no speed claim." if data["provisional"]
            else "Warm-call medians; higher throughput is better.",
            *lines,
            "Two complete polars per timing sample. Batch: two airfoils, float64. XFOIL runs as a black box; process and I/O included."]
    footer(fig, data, lines)
    if failed:
        fig.text(0.05, 0.197, "Unconverged points are marked above; every angle and convergence flag remains in the JSON.",
                 color=MUTED, fontsize=8)
    return fig


def verification_figure(data):
    fig, axes = frame("Errors against Lanchester–Prandtl and Glauert solutions",
                      "Independent lift-slope and span-efficiency checks | alpha = 0.5 deg", height=6.6)
    for ax, reference, title in zip(axes.flat, ("elliptic", "glauert"),
                                    ("Elliptic planform", "Rectangular and tapered planforms")):
        labels, values = [], []
        for solver in ("fourier", "linear", "nonlinear"):
            rows = [row for row in data["rows"] if row["reference"] == reference and row["solver"] == solver]
            if not rows:
                continue
            error = max(max(abs(row["slope_per_rad"] / row["slope_reference_per_rad"] - 1),
                            abs(row["e"] / row["e_reference"] - 1)) for row in rows)
            labels.append({"fourier": "Fourier", "linear": "Linear LLT", "nonlinear": "Nonlinear LLT"}[solver])
            values.append(100 * error)
        bars(ax, labels, values, [INK] * len(values), xlabel="Largest relative error in lift slope or span efficiency [%]",
             value_labels=[f"{v:.4f}%" for v in values])
        ax.set_title(title, color=INK, fontsize=12, pad=16)
    fig.subplots_adjust(left=0.13, wspace=0.55, top=0.65)
    footer(fig, data, [
        "Verification report V1 and V2; 40 spanwise panels (Glauert Fourier: 60 terms).",
        "Verification of these theories is not experimental validation or a general accuracy guarantee."])
    return fig


def update_readme_status(path, data):
    """Replace only the marked status paragraph from the measurement flag."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if data["provisional"]:
        sentence = ("These are **provisional pipeline measurements on a shared machine**. "
                    "They do not establish a speed advantage. Final measurements require a quiet machine.")
    else:
        sentence = (f"These measurements use warm-call medians of {data['repeats']} repeats on a quiet machine. "
                    "The data records state the mesh, sample count and tool coverage. Small differences can be noise.")
    replacement = "<!-- benchmark-status:start -->\n" + sentence + "\n<!-- benchmark-status:end -->"
    updated, count = re.subn(r"<!-- benchmark-status:start -->.*?<!-- benchmark-status:end -->",
                            lambda match: replacement, text, flags=re.S)
    if count != 1:
        raise ValueError("The README needs exactly one benchmark-status block.")
    if updated != text:
        path.write_text(updated, encoding="utf-8")


def update_illustration_captions(path, data_dir, only):
    """Write case inputs and asset counts from the stored illustration data."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    for name in ("hero", "wake"):
        if only is not None and name not in only:
            continue
        data = json.loads((data_dir / (name + ".json")).read_text(encoding="utf-8"))
        if name == "hero":
            controls = "; ".join(f"{c['name']} {'+/-' if not c['symmetric'] else '+'}"
                                 f"{c['deflection_deg']:g} deg" for c in data["controls"])
            models = "Ventorum-VLM and Ventorum-3DP" if data["panel3d"]["converged"] else "Ventorum-VLM"
            pressure = ("3DP colours show surface Cp." if data["panel3d"]["converged"]
                        else "3DP colours, when available, show surface Cp.")
            caption = (
                f"*{models}: {data['case'][0].lower() + data['case'][1:]}, "
                f"with {data['section_shape']} sections. "
                f"Alpha {data['alpha_deg']:g} deg, {data['V_inf_m_s']:g} m/s; {controls}.*<br>\n"
                "*Inviscid, attached-flow illustration. VLM colours show panel pressure difference; "
                f"{pressure} Independent colour scales clip at the stated percentiles. "
                "[Illustration dimensions](validation/readme/example_data.py) and "
                "[solved data](docs/_static/readme/data/hero.json).*")
            if not data["panel3d"]["converged"]:
                caption += ("\n\nThe 3DP view is unavailable: the closed surfaces intersect. "
                            "The panel solver refuses that geometry; no 3DP pressure result is shown.")
        else:
            caption = (
                f"*Ventorum-VLM unsteady vortex rings: tapered wing, AR {data['wing']['aspect_ratio']:.1f}, "
                f"taper {data['wing']['taper_ratio']:g}, leading-edge sweep {data['wing']['sweep_le_deg']:g} deg; "
                f"alpha {data['alpha_deg']:g} deg, {data['V_inf_m_s']:g} m/s; 1-cosine upward gust of "
                f"{data['gust_amplitude_m_s']:g} m/s over {data['gust_length_m']:g} m. "
                "Wind axes. The gust moves with the air, so the wake shed inside it rises. "
                "Wake colours show the shed vortex strength.*<br>\n"
                f"*Inviscid, attached flow with a prescribed wake and no roll-up. "
                f"{len(data['frames'])} stored solver snapshots; playback is slowed. "
                "[Animation data](docs/_static/readme/data/wake.json); "
                "[unsteady scope](docs/user/how_to_time_response.md).*")
        replacement = f"<!-- {name}-caption:start -->\n{caption}\n<!-- {name}-caption:end -->"
        text, count = re.subn(f"<!-- {name}-caption:start -->.*?<!-- {name}-caption:end -->",
                             lambda match, replacement=replacement: replacement, text, flags=re.S)
        if count != 1:
            raise ValueError(f"The README needs exactly one {name}-caption block.")
    if text != path.read_text(encoding="utf-8"):
        path.write_text(text, encoding="utf-8")


def build_figures(data_dir, only=None):
    """Return inspectable figures; every axis, including time, is linear."""
    data_dir = Path(data_dir)
    builders = {"comparison": ("accuracy", comparison_figure),
                "throughput": ("benchmarks", throughput_figure),
                "benchmarks": ("benchmarks", benchmark_figure),
                "verification": ("verification", verification_figure),
                "hero": ("hero", hero_figure), "airfoils": ("airfoils", airfoil_figure)}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "figure.facecolor": "white",
                         "axes.facecolor": "white", "axes.labelcolor": INK, "savefig.facecolor": "white"}):
        return {name + ".png": build(json.loads((data_dir / (source + ".json")).read_text(encoding="utf-8")))
                for name, (source, build) in builders.items() if only is None or name in only}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ASSETS / "data")
    parser.add_argument("--out", type=Path, default=ASSETS)
    parser.add_argument("--readme", type=Path, default=ROOT / "README.md")
    parser.add_argument("--only", help="Comma-separated asset names without extensions; all by default.")
    args = parser.parse_args(argv)
    only = None if args.only is None else args.only.split(",")
    if only is not None and set(only) - {"comparison", "throughput", "benchmarks", "verification", "hero", "airfoils", "wake"}:
        parser.error("Unknown figure name.")
    args.out.mkdir(parents=True, exist_ok=True)
    for name, fig in build_figures(args.data_dir, only).items():
        fig.savefig(args.out / name, dpi=100, metadata={"Software": "Ventorum figure generator"})
        plt.close(fig)
        size = (args.out / name).stat().st_size
        if size > 300_000:
            raise ValueError(f"{name} exceeds the 300 kB asset budget.")
        print(f"Wrote {name} (1600 px wide, {size} bytes)")
    if only is None or "wake" in only:
        data = json.loads((args.data_dir / "wake.json").read_text(encoding="utf-8"))
        with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10, "axes.labelcolor": INK}):
            fig, animation = wake_animation(data)
            animation.save(args.out / "wake.gif", writer=PillowWriter(fps=12), dpi=100)
            plt.close(fig)
        size = (args.out / "wake.gif").stat().st_size
        if size >= 4_000_000:
            raise ValueError("wake.gif exceeds the 4 MB asset budget.")
        print(f"Wrote wake.gif ({len(data['frames'])} frames, {size} bytes)")
    # Temporary offline renders do not edit the checkout.
    if args.out.absolute() == ASSETS.absolute():
        data = json.loads((args.data_dir / "benchmarks.json").read_text(encoding="utf-8"))
        update_readme_status(args.readme, data)
        update_illustration_captions(args.readme, args.data_dir, only)


if __name__ == "__main__":
    main()
