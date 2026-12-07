"""10-run Monte Carlo on REAL ArduPlane QuadPlane Tailsitter SITL (echelon climb + intercept)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np

from eval.plotting import save_monte_carlo_plot
from eval.run_arduplane_sitl import run_arduplane_sitl_mission


def main() -> None:
    parser = argparse.ArgumentParser(description="Real ArduPlane SITL Monte Carlo")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--speedup", type=int, default=2)
    parser.add_argument("--seed", type=int, default=3000)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    cpas: list[float] = []
    hits = 0
    echelon_ok = 0
    optical_ok = 0
    max_speeds: list[float] = []
    summary_rows: list[dict] = []

    for i in range(args.runs):
        alt_m = float(rng.uniform(450.0, 900.0))
        tgt_speed_kmh = float(rng.uniform(120.0, 200.0))
        cross_deg = float(rng.uniform(65.0, 115.0))
        pass_x = float(rng.uniform(450.0, 650.0))
        wind = (float(rng.uniform(-5.0, 5.0)), float(rng.uniform(-5.0, 5.0)), 0.0)

        res = run_arduplane_sitl_mission(
            target_alt_m=alt_m,
            target_speed_kmh=tgt_speed_kmh,
            crossing_deg=cross_deg,
            pass_x_m=pass_x,
            wind_ned=wind,
            speedup=args.speedup,
            camera_latency_s=0.033,
            seed=args.seed + i * 13,
            name=f"ap_mc_{i:02d}",
            container_name=f"p1sun_mc_{i:02d}",
        )
        sr = res.sim_result
        cpas.append(sr.cpa_m)
        max_speeds.append(sr.max_speed_kmh)
        if sr.hit:
            hits += 1
        if res.echelon_reached and res.transition_done:
            echelon_ok += 1
        if not np.isnan(sr.optical_lock_first_range_m):
            optical_ok += 1

        summary_rows.append(
            {
                "run": i + 1,
                "hit": sr.hit,
                "cpa_m": round(sr.cpa_m, 3),
                "target_alt_m": round(alt_m, 1),
                "max_alt_m": round(res.max_alt_m, 1),
                "tgt_speed_kmh": round(tgt_speed_kmh, 1),
                "cross_deg": round(cross_deg, 1),
                "max_speed_kmh": round(sr.max_speed_kmh, 1),
                "echelon_reached": res.echelon_reached,
                "transition_done": res.transition_done,
                "optical_lock_pct": round(sr.optical_lock_pct_terminal, 1),
                "modes": res.modes_visited,
            }
        )
        print(
            f"[{i+1:02d}/{args.runs}] {'HIT ' if sr.hit else 'MISS'} "
            f"CPA={sr.cpa_m:5.2f}m  Alt={alt_m:4.0f}m(max {res.max_alt_m:4.0f}m)  "
            f"Tgt={tgt_speed_kmh:5.1f}km/h  MaxSpd={sr.max_speed_kmh:5.1f}km/h  "
            f"Ech={res.echelon_reached}  Lock={sr.optical_lock_pct_terminal:5.1f}%  "
            f"Modes={'->'.join(res.modes_visited)}"
        )

    out_dir = Path("outputs/arduplane_sitl_mc")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps(summary_rows, indent=2), encoding="utf-8")
    plot_p = save_monte_carlo_plot(cpas, out_dir / "summary.png")

    print("=" * 68)
    print(f"REAL ArduPlane QuadPlane Tailsitter SITL Monte Carlo ({args.runs} runs):")
    print(f"  Echelon Climb & Transition: {echelon_ok}/{args.runs} ({100.0*echelon_ok/args.runs:.1f}%)")
    print(f"  Optical Handover Acquired:  {optical_ok}/{args.runs} ({100.0*optical_ok/args.runs:.1f}%)")
    print(f"  Intercept Hit (CPA<=1.5 m): {hits}/{args.runs} ({100.0*hits/args.runs:.1f}%)")
    print(f"  Median CPA:                 {np.median(cpas):.3f} m")
    print(f"  90th-percentile CPA:        {np.percentile(cpas, 90):.3f} m")
    print(f"  Mean Max Speed:             {np.mean(max_speeds):.1f} km/h")
    print(f"  Saved results & plot:       {out_dir}")
    print("=" * 68)


if __name__ == "__main__":
    main()
