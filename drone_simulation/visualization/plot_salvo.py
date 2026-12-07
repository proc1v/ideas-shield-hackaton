"""Multi-target salvo scene: target/interceptor pairs in matching colours."""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from config import SimulationConfig
from simulation.salvo import SalvoResult
from visualization import style


def plot_salvo_3d(result: SalvoResult, base: SimulationConfig, title: str | None = None) -> Figure:
    """Draw every target/interceptor pair in one 3D scene, colour-matched.

    Pair ``i`` gets its own colour: the target's truth track (solid), its
    detections (x markers), and its interceptor's flight (dashed) share it,
    with the intercept point starred when the engagement hit.

    Args:
        result: Output of :func:`simulation.salvo.run_salvo`.
        base: Shared simulation configuration (radar placement, time).
        title: Figure title; defaults to a per-pair outcome summary.

    Returns:
        The matplotlib figure (not shown).
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_rcparams()
    fig = plt.figure(figsize=(13, 9))
    ax = fig.add_subplot(projection="3d")

    radar = np.asarray(base.radar.position_m, float)
    n = len(result.engagements)
    outcomes = []
    points = [radar[None, :]]
    handles = [Line2D([], [], color=style.TEXT_PRIMARY, marker=style.RADAR["marker"], linestyle="",
                      label=style.RADAR["label"])]

    for i, eng in enumerate(result.engagements):
        color = plt.get_cmap("plasma")(0.12 + 0.76 * i / max(n - 1, 1))
        t = eng.truth
        ax.plot(t.positions[:, 0], t.positions[:, 1], t.positions[:, 2], color=color, linewidth=1.8)
        det = np.array([o.measured.as_array() for o in eng.observations if o.measured is not None])
        if len(det):
            from geometry.coordinates import radar_to_cartesian

            det_enu = radar_to_cartesian(det[:, 0], det[:, 1], det[:, 2], radar).reshape(-1, 3)
            ax.scatter(det_enu[:, 0], det_enu[:, 1], det_enu[:, 2], color=color, marker="x", s=8,
                       alpha=0.45, depthshade=False)
        flight = eng.interceptor.trajectory.positions
        ax.plot(flight[:, 0], flight[:, 1], flight[:, 2], color=color, linewidth=2.4, linestyle="--")
        ax.scatter(flight[0, 0], flight[0, 1], flight[0, 2], color=color, marker="v", s=70, depthshade=False)
        points += [t.positions, flight]
        if eng.interceptor.intercept:
            hit = eng.interceptor.intercept_position
            ax.scatter(*hit, color=color, marker="*", s=180, depthshade=False)
            outcome = f"hit, miss {eng.interceptor.miss_distance_m:.2f} m"
        else:
            outcome = f"no intercept (miss {eng.interceptor.miss_distance_m:.0f} m)"
        outcomes.append(f"pair {i + 1}: {outcome}")
        handles.append(Line2D([], [], color=color, linewidth=2, label=f"target {i + 1} + interceptor {i + 1}"))

    pts = np.vstack(points)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    pad = 0.05 * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(min(lo[2], radar[2]), hi[2])
    ax.set_box_aspect(np.maximum(hi - lo, 0.05 * float((hi - lo).max())))
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_zlabel("Up [m]")
    ax.view_init(elev=25, azim=-60)
    ax.legend(handles=handles, loc="upper left", fontsize=8)
    if title is None:
        title = "Salvo: " + " | ".join(outcomes)
    elif len(outcomes) <= 3:
        title = title + " | " + " | ".join(outcomes)
    ax.set_title(title)
    fig.tight_layout()
    return fig
