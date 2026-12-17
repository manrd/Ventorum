"""Plot the actual finite wake paths from a steady relaxation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

if TYPE_CHECKING:
    from ventorum.solvers.relaxed_wake import RelaxedWake


def plot_relaxed_wake(wake: RelaxedWake, ax=None) -> plt.Figure:
    """Plot the attached wake in body axes. Omit the parallel continuation.

    Parameters
    ----------
    wake : RelaxedWake
        Solved wake with one node array [m] per lifting surface.
    ax : matplotlib.axes.Axes or None
        Optional 3D axes.

    Returns
    -------
    matplotlib.figure.Figure
        Figure with the paths, trailing edges and exit traces.
    """
    if ax is None:
        ax = plt.figure(figsize=(10, 6), layout="constrained").add_subplot(projection="3d")
    for i, sheet in enumerate(wake.nodes):
        color = f"C{i % 10}"
        for path in sheet.transpose(1, 0, 2):
            ax.plot(*path.T, color=color, linewidth=1.0, alpha=0.85)
        ax.plot_wireframe(
            *sheet.transpose(2, 0, 1), rstride=max(1, len(sheet) // 12), cstride=0, color=color, linewidth=0.5, alpha=0.4
        )
        ax.plot(*sheet[0].T, color="#172b40", linewidth=2, label="Trailing edge" if not i else None)
        ax.plot(*sheet[-1].T, color="#b55227", linewidth=2, label="Exit trace" if not i else None)
    points = np.vstack([w.reshape(-1, 3) for w in wake.nodes])
    span = np.ptp(points, axis=0)
    centre = 0.5 * (points.max(0) + points.min(0))
    size = 1.08 * np.maximum(span, 0.18 * span.max())
    # Keep the limits in metres when the plot normalizes its aspect vector.
    ax.set_box_aspect(tuple(size))
    for setter, mid, width in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), centre, size):
        setter(mid - width / 2, mid + width / 2)
    for axis, count in zip((ax.xaxis, ax.yaxis, ax.zaxis), (4, 5, 3)):
        axis.set_major_locator(MaxNLocator(nbins=count))
        axis.labelpad = 14
    ax.tick_params(labelsize=9, pad=1)
    status = "converged paths" if wake.converged else "last iterate, no convergence"
    ax.set(xlabel="x aft [m]", ylabel="y right [m]", zlabel="z up [m]", title=f"Experimental relaxed wake ({status})")
    ax.view_init(elev=28, azim=-145)
    ax.legend(loc="upper right")
    return ax.figure
