"""CLI runner for single Eolka intercept scenarios."""

from __future__ import annotations

import argparse
from pathlib import Path

from eval.plotting import save_trajectory_and_telemetry_plots
from sim.world import load_yaml, run_simulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an Eolka intercept scenario")
    parser.add_argument("--config", required=True, help="Path to scenario YAML")
    parser.add_argument("--save-video", action="store_true", help="Export 60 FPS HUD MP4")
    parser.add_argument("--save-plots", action="store_true", help="Export 3D & telemetry PNGs")
    parser.add_argument("--save-dataset", action="store_true", help="Export YOLO + JSONL frames")
    args = parser.parse_args()

    raw_cfg = load_yaml(args.config)
    if "frame" in raw_cfg:
        # Shared frame-annotated scenario (drone_simulation/scenario_io schema)
        from sim.scenario_adapter import load_world_scenario

        cfg = load_world_scenario(args.config)
    else:
        cfg = raw_cfg
    name = raw_cfg.get("name", Path(args.config).stem)
    out_dir = Path("outputs") / name

    video_path = out_dir / "hud_camera.mp4" if args.save_video else None
    dataset_dir = out_dir / "dataset" if args.save_dataset else None

    res = run_simulation(
        scenario_cfg=cfg,
        save_video_path=video_path,
        save_dataset_dir=dataset_dir,
    )

    print("=" * 60)
    print(f"Scenario:             {name}")
    print(f"Outcome:              {'HIT' if res.hit else 'MISS'}")
    print(f"CPA Miss Distance:    {res.cpa_m:.3f} m  (at t={res.cpa_time_s:.2f} s)")
    print(f"Assigned Target ID:   {res.assigned_target_id}")
    print(f"Launch-to-CPA Range:  {res.launch_range_m:.1f} m")
    print(f"Optical Lock Range:   {res.optical_lock_first_range_m:.1f} m")
    print(f"Terminal Lock Rate:   {res.optical_lock_pct_terminal:.1f}%")
    print(f"Terminal Duration:    {res.terminal_duration_s:.2f} s")
    print(f"Max Speed:            {res.max_speed_kmh:.1f} km/h")
    print(f"Max G-load:           {res.max_g_load:.2f} g")
    print(f"Avg Onboard Step:     {res.avg_step_ms:.2f} ms ({1000.0/max(res.avg_step_ms, 1e-3):.0f} Hz cap)")
    print("=" * 60)

    if args.save_plots:
        traj_p, telem_p = save_trajectory_and_telemetry_plots(res, out_dir, title=name)
        print(f"Saved plots: {traj_p}, {telem_p}")
    if args.save_video:
        print(f"Saved video: {video_path}")
    if args.save_dataset:
        print(f"Saved dataset: {dataset_dir}")


if __name__ == "__main__":
    main()
