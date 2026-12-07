"""30-run P1-SUN stress-test Monte Carlo (310-380 km/h, 50ms latency, 10% dropout)."""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from eval.plotting import save_monte_carlo_plot
from sim.world import load_yaml, run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-SUN stress-test Monte Carlo")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=2000)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    p1sun_cfg = load_yaml(root / "configs/p1sun_3kg.yaml")

    rng = np.random.default_rng(args.seed)
    cpas: list[float] = []
    hits = 0
    lock_pcts: list[float] = []
    max_speeds: list[float] = []

    for i in range(args.runs):
        tgt_speed_kmh = float(rng.uniform(120.0, 200.0))
        tgt_speed = tgt_speed_kmh / 3.6
        alt_m = float(rng.uniform(450.0, 950.0))
        cross_deg = float(rng.uniform(60.0, 120.0))
        p1sun_speed_kmh = float(rng.uniform(330.0, 390.0))
        p1sun_speed = p1sun_speed_kmh / 3.6
        wind_x = float(rng.uniform(-6.0, 6.0))
        wind_y = float(rng.uniform(-6.0, 6.0))

        pass_x = float(rng.uniform(420.0, 640.0))
        heading_rad = np.radians(cross_deg)
        vel_tgt = np.array(
            [tgt_speed * np.cos(heading_rad), tgt_speed * np.sin(heading_rad), 0.0]
        )
        p_cross = np.array([pass_x, 0.0, -alt_m])
        p_start = p_cross - vel_tgt * 28.0

        cfg = {
            "name": f"p1sun_mc_{i:02d}",
            "seed": args.seed + i * 11,
            "max_time_s": 50.0,
            "hit_radius_m": 1.5,
            "start_phase": "STANDBY_RADAR",
            "handover_range_m": 920.0,
            "camera_latency_s": 0.050,  # 50 ms RPi 5 + Hailo delay
            "drop_det_prob": 0.10,      # 10% missed detections
            "wind_ned": [wind_x, wind_y, 0.0],
            "interceptor": {
                "pos_ned": [0.0, 0.0, 0.0],
                "vel_ned": [0.0, 0.0, 0.0],
                "q_ned_from_copter": [1.0, 0.0, 0.0, 0.0],
                "thrust_norm": 0.0,
                "cruise_speed_m_s": p1sun_speed,
            },
            "targets": [
                {
                    "id": 1,
                    "pos_ned": p_start.tolist(),
                    "vel_ned": vel_tgt.tolist(),
                    "wingspan_m": 2.2,
                    "length_m": 1.5,
                }
            ],
            "radar": {
                "max_range_m": 20000.0,
                "update_hz": 4.0,
                "sigma_pos_m": 14.0,
                "sigma_alt_m": 12.0,
                "sigma_vel_m_s": 2.2,
            },
            "vision_env": {"enable_clouds": True, "noise_std": 2.5},
        }

        res = run_simulation(cfg, eolka_cfg=p1sun_cfg)
        cpas.append(res.cpa_m)
        lock_pcts.append(res.optical_lock_pct_terminal)
        max_speeds.append(res.max_speed_kmh)
        if res.hit:
            hits += 1
        print(
            f"[{i+1:02d}/{args.runs}] {'HIT ' if res.hit else 'MISS'} "
            f"CPA={res.cpa_m:5.2f}m  V_tgt={tgt_speed_kmh:5.1f}km/h  "
            f"V_cmd={p1sun_speed_kmh:5.1f}km/h (max={res.max_speed_kmh:5.1f})  "
            f"Alt={alt_m:5.0f}m  Cross={cross_deg:5.1f}deg  Lock={res.optical_lock_pct_terminal:5.1f}%"
        )

    hit_rate = 100.0 * hits / max(1, args.runs)
    med_cpa = float(np.median(cpas))
    p90_cpa = float(np.percentile(cpas, 90))
    print("=" * 64)
    print(f"P1-SUN Stress Monte Carlo ({args.runs} runs, 50ms delay + 10% dropout):")
    print(f"  Hit Rate (CPA <= 1.5 m): {hits}/{args.runs} ({hit_rate:.1f}%)")
    print(f"  Median CPA:              {med_cpa:.3f} m")
    print(f"  90th-percentile CPA:     {p90_cpa:.3f} m")
    print(f"  Mean Terminal Lock %:    {np.mean(lock_pcts):.1f}%")
    print(f"  Mean Max Speed:          {np.mean(max_speeds):.1f} km/h")
    print("=" * 64)

    plot_p = save_monte_carlo_plot(cpas, Path("outputs/p1sun_stress_mc_summary.png"))
    print(f"Saved summary histogram: {plot_p}")


if __name__ == "__main__":
    main()
