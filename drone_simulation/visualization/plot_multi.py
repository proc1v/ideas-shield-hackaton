"""Top-down multi-target tracking view: truth vs tracks, association quality.

Truth tracks and detections are coloured by target label; tracker outputs
are dashed lines coloured by the label each track is predominantly
associated with — a track swap shows up as a dashed line following the
wrong colour.
"""

from __future__ import annotations

import numpy as np
from matplotlib.figure import Figure

from config import SimulationConfig
from estimation.multi_tracker import MultiTrackResult, majority_labels
from models.radar_measurement import MergedScan
from models.state import Trajectory
from visualization import style


def _label_color(label: int) -> str:
    """Stable colour per target label (up to 5 labels)."""
    cmap = plt_colormap()
    return cmap(0.15 + 0.7 * label / 4.0)


def plt_colormap():
    import matplotlib.pyplot as plt

    return plt.get_cmap("plasma")


def plot_multi_topdown(
    result: MultiTrackResult,
    truths: list[Trajectory],
    scans: list[MergedScan],
    base: SimulationConfig,
    title: str | None = None,
) -> Figure:
    """Draw truth paths, detections (by label), and tracker outputs (by track)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    style.apply_rcparams()
    fig, ax = plt.subplots(figsize=(13, 9))
    radar = np.asarray(base.radar.position_m, float)
    maj = majority_labels(result)

    handles = []
    for label, truth in enumerate(truths):
        color = _label_color(label)
        ax.plot(truth.positions[:, 0], truth.positions[:, 1], color=color, linewidth=1.8)
        ax.annotate(f"target {label}", truth.positions[-1, :2], xytext=(6, 6),
                    textcoords="offset points", color=color, fontsize=10, fontweight="bold")
        handles.append(Line2D([], [], color=color, linewidth=1.8, label=f"truth target {label}"))

    # detections, coloured by their truth label
    for label, truth in enumerate(truths):
        pts = []
        for scan in scans:
            for det, det_label in zip(scan.detections, scan.truth_labels):
                if det_label == label:
                    from geometry.coordinates import radar_to_cartesian

                    pts.append(radar_to_cartesian(
                        np.array([det.range_m]), np.array([det.azimuth_deg]),
                        np.array([det.elevation_deg]), radar)[0])
        if pts:
            p = np.array(pts)
            ax.scatter(p[:, 0], p[:, 1], color=_label_color(label), marker="x", s=8, alpha=0.45)

    # tracker outputs, coloured by the label each track is matched to
    for ti, track in enumerate(result.tracks):
        label = maj[ti]
        color = _label_color(label) if label is not None else style.TEXT_SECONDARY
        ax.plot(track.positions[:, 0], track.positions[:, 1], color=color, linewidth=2.2, linestyle="--")
        end = track.positions[-1, :2]
        label_txt = f" (label {label})" if label is not None else ""
        ax.annotate(f"track {result.track_ids[ti]}{label_txt}", end, xytext=(6, -12),
                    textcoords="offset points", color=color, fontsize=9)

    ax.scatter(*radar[:2], color=style.TEXT_PRIMARY, marker=style.RADAR["marker"], s=90, zorder=5)
    handles.append(Line2D([], [], color=style.TEXT_PRIMARY, marker=style.RADAR["marker"], linestyle="",
                          label=style.RADAR["label"]))
    ax.set_aspect("equal")
    ax.set_xlabel("East [m]")
    ax.set_ylabel("North [m]")
    ax.set_title(title or "Multi-target tracking: truth (solid) vs tracker output (dashed), by target label")
    ax.legend(handles=handles, loc="lower left", fontsize=8)
    fig.tight_layout()
    return fig
