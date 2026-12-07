"""3D trajectory and telemetry plotting utilities."""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.world import SimulationResult


def save_trajectory_and_telemetry_plots(
    result: SimulationResult, out_dir: str | Path, title: str = "Eolka Intercept"
) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    recs = result.records

    m_pos = np.array([r.pos_ned for r in recs])
    t_pos = np.array([r.target_pos_ned for r in recs])
    times = np.array([r.time_s for r in recs])

    # 1. 3D Trajectory plot (East, North, Altitude = -Z)
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(m_pos[:, 1], m_pos[:, 0], -m_pos[:, 2], label="Eolka Interceptor", linewidth=2.0)
    ax.plot(t_pos[:, 1], t_pos[:, 0], -t_pos[:, 2], "--", label="Molniya Target", linewidth=2.0)

    # Phase markers
    handover_idx = next((i for i, r in enumerate(recs) if r.phase == "OPTICAL_HANDOVER"), None)
    term_idx = next((i for i, r in enumerate(recs) if r.phase == "TERMINAL_OPTICAL_PN"), None)
    ax.scatter([m_pos[0, 1]], [m_pos[0, 0]], [-m_pos[0, 2]], c="green", s=60, label="Start")
    if handover_idx is not None:
        ax.scatter(
            [m_pos[handover_idx, 1]],
            [m_pos[handover_idx, 0]],
            [-m_pos[handover_idx, 2]],
            c="orange",
            s=60,
            label="Optical Handover",
        )
    if term_idx is not None:
        ax.scatter(
            [m_pos[term_idx, 1]],
            [m_pos[term_idx, 0]],
            [-m_pos[term_idx, 2]],
            c="purple",
            s=60,
            label="Terminal Optical PN",
        )
    ax.scatter([m_pos[-1, 1]], [m_pos[-1, 0]], [-m_pos[-1, 2]], c="red", s=80, marker="x", label=f"CPA ({result.cpa_m:.2f} m)")

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Altitude (m)")
    ax.set_title(f"{title} — 3D Intercept ({'HIT' if result.hit else 'MISS'}, CPA={result.cpa_m:.2f} m)")
    ax.legend(loc="best")
    traj_path = out / "trajectory_3d.png"
    fig.tight_layout()
    fig.savefig(traj_path, dpi=150)
    plt.close(fig)

    # 2. Telemetry plots
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    axes[0, 0].plot(times, [r.speed_kmh for r in recs], color="tab:blue")
    axes[0, 0].set_ylabel("Speed (km/h)")
    axes[0, 0].set_title("Interceptor Speed")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].plot(times, [r.alt_m for r in recs], label="Eolka", color="tab:green")
    axes[0, 1].plot(times, [-r.target_pos_ned[2] for r in recs], "--", label="Molniya", color="tab:gray")
    axes[0, 1].set_ylabel("Altitude (m)")
    axes[0, 1].set_title("Altitude Profile")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(times, [r.range_m for r in recs], color="tab:red")
    axes[1, 0].set_ylabel("Range (m)")
    axes[1, 0].set_title("Slant Range to Target")
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].plot(times, [np.degrees(r.los_rate_rad_s) for r in recs], color="tab:purple")
    axes[1, 1].set_ylabel("LOS rate (deg/s)")
    axes[1, 1].set_title("Inertial LOS Angular Rate")
    axes[1, 1].grid(True, alpha=0.3)

    axes[2, 0].plot(times, [r.g_load for r in recs], color="tab:orange")
    axes[2, 0].set_ylabel("Load (g)")
    axes[2, 0].set_xlabel("Time (s)")
    axes[2, 0].set_title("Normal / Specific Force Load")
    axes[2, 0].grid(True, alpha=0.3)

    rates = np.array([r.copter_rates for r in recs])
    axes[2, 1].plot(times, rates[:, 0], label="Copter Roll (=Yaw)")
    axes[2, 1].plot(times, rates[:, 1], label="Copter Pitch")
    axes[2, 1].plot(times, rates[:, 2], label="Copter Yaw (=-Roll)")
    axes[2, 1].set_ylabel("Rate (rad/s)")
    axes[2, 1].set_xlabel("Time (s)")
    axes[2, 1].set_title("ArduCopter Body Rate Commands")
    axes[2, 1].legend(fontsize=8)
    axes[2, 1].grid(True, alpha=0.3)

    telem_path = out / "telemetry.png"
    fig.tight_layout()
    fig.savefig(telem_path, dpi=150)
    plt.close(fig)
    return traj_path, telem_path


def save_monte_carlo_plot(cpas: list[float], out_path: str | Path) -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(cpas, bins=15, color="steelblue", edgecolor="black", alpha=0.85)
    ax.axvline(1.2, color="red", linestyle="--", linewidth=1.8, label="Hit Threshold (1.2 m)")
    ax.set_xlabel("Closest Point of Approach / Miss Distance (m)")
    ax.set_ylabel("Runs")
    ax.set_title(f"Monte Carlo Miss Distance Distribution (N={len(cpas)})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p
