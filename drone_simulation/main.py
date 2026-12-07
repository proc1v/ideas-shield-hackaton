"""Run the full pipeline: truth -> radar -> Kalman filter -> metrics -> plots.

Usage (from any directory)::

    python drone_simulation/main.py                 # default config, show windows
    python drone_simulation/main.py --no-show       # just save PNGs
    python drone_simulation/main.py --seed 7 --filter converted
    python drone_simulation/main.py --no-show --offset 35 --sweep   # curved pursuit + sweep figure
    python drone_simulation/main.py --no-show --chase --sweep       # tail-chase scenario
    python drone_simulation/main.py --no-show --sites               # one scene per chase launch site
    python drone_simulation/main.py --no-show --examples            # one scene per target trajectory example
    python drone_simulation/main.py --no-show --salvo               # two-target salvo scene
    python drone_simulation/main.py --no-show --multi               # Phase B multi-tracker on crossing transits
    python drone_simulation/main.py --no-show --closed-loop         # Phase C closed-loop salvo
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from config import (
    CHASE_CONFIG,
    CHASE_START_SITES,
    CLOSED_LOOP_SALVO_CONFIG,
    CROSSING_DURATION_S,
    CROSSING_TRANSITS,
    DEFAULT_CONFIG,
    SALVO_CONFIG,
    SimulationConfig,
    TARGET_TURN_EXAMPLES,
)  # noqa: E402
from estimation.evaluation import EstimationErrors, compute_estimation_errors  # noqa: E402
from estimation.kalman_filter import RadarTracker, TrackHistory  # noqa: E402
from geometry.coordinates import radar_to_cartesian  # noqa: E402
from models.radar_measurement import RadarObservation, observations_to_arrays  # noqa: E402
from models.state import Trajectory  # noqa: E402
from simulation.interceptor import InterceptorResult, simulate_intercept  # noqa: E402
from simulation.radar_simulator import RadarSimulator  # noqa: E402
from simulation.target_motion import simulate_target  # noqa: E402


@dataclass
class SimulationResult:
    """Everything produced by one run."""

    config: SimulationConfig
    truth: Trajectory
    observations: list[RadarObservation]
    radar_arrays: dict[str, np.ndarray]
    detection_positions: np.ndarray
    track: TrackHistory
    errors: EstimationErrors
    interceptor: InterceptorResult | None


def run(config: SimulationConfig = DEFAULT_CONFIG) -> SimulationResult:
    """Execute the simulation and estimation (no plotting)."""
    rng = np.random.default_rng(config.seed)

    truth = simulate_target(config.target, config.time)

    radar = RadarSimulator(config.radar, rng)
    observations = radar.simulate(truth)
    arrays = observations_to_arrays(observations)
    det = arrays["detected"]
    m = arrays["measured"][det]
    detection_positions = radar_to_cartesian(m[:, 0], m[:, 1], m[:, 2], config.radar.position_m).reshape(-1, 3)

    assumed_noise = config.kalman.measurement_noise or config.radar.noise
    tracker = RadarTracker(config.kalman, config.radar.position_m, assumed_noise)
    track = tracker.run(observations)
    if len(track.times) == 0:
        raise RuntimeError("Target was never detected; check radar max range / detection probability.")
    errors = compute_estimation_errors(track, truth)

    interceptor = None
    if config.interceptor.enabled:
        if config.interceptor.guidance_source not in ("truth", "track"):
            raise ValueError(f"unknown guidance_source {config.interceptor.guidance_source!r}")
        if config.interceptor.guidance_source == "track":
            interceptor = simulate_intercept(
                config.target.initial_position_m,
                config.target.velocity_mps,
                config.interceptor,
                target_track=track,
                target_trajectory=truth,  # score the outcome against the real target
            )
        else:
            interceptor = simulate_intercept(
                config.target.initial_position_m,
                config.target.velocity_mps,
                config.interceptor,
                target_trajectory=truth,
            )

    return SimulationResult(config, truth, observations, arrays, detection_positions, track, errors, interceptor)


def save_launch_site_scenes(config: SimulationConfig, output_dir: Path, dpi: int) -> list[Path]:
    """Render one 3D scene per named chase launch site (``--sites``).

    Each scene shows the ground-truth target track and the interceptor
    flight from that site; the filename carries the site name.
    """
    from visualization.plot_3d import plot_scene_3d

    truth = simulate_target(config.target, config.time)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, site in CHASE_START_SITES.items():
        icfg = dataclasses.replace(config.interceptor, launch_position_m=site)
        res = simulate_intercept(config.target.initial_position_m, config.target.velocity_mps, icfg)
        outcome = (
            f"hit t = {res.intercept_time:.2f} s, miss {res.miss_distance_m:.2f} m"
            if res.intercept
            else f"no hit, closest approach {res.miss_distance_m:.1f} m"
        )
        title = f"Tail chase from '{name}' {site}: {outcome}"
        fig = plot_scene_3d(
            config.radar.position_m,
            truth.positions,
            interceptor=res,
            scale_bar_m=config.visualization.scale_bar_m,
            title=title,
        )
        path = output_dir / f"launch_site_{name}.png"
        fig.savefig(path, dpi=dpi)
        paths.append(path)
        print(f"{name:14s} {site} -> {outcome}, peak |a| {res.peak_lateral_accel_mps2:.1f} m/s^2")
    return paths


def save_target_examples(config: SimulationConfig, output_dir: Path, dpi: int) -> list[Path]:
    """Render one 3D scene per example target trajectory (``--examples``).

    Each example flies the configured target with a fixed turn rate from
    :data:`TARGET_TURN_EXAMPLES` (straight plus coordinated turns) through
    the full radar -> KF -> interceptor pipeline, and annotates the scene
    with the tracker RMSE and the engagement outcome.
    """
    from visualization.plot_3d import plot_scene_3d

    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, rate in TARGET_TURN_EXAMPLES.items():
        example_cfg = dataclasses.replace(config, target=dataclasses.replace(config.target, turn_rate_deg_s=rate))
        result = run(example_cfg)
        pos_rmse, _ = result.errors.rmse(after_s=result.errors.times[0] + 10.0)
        ic = result.interceptor
        if rate:
            radius = np.linalg.norm(np.asarray(config.target.velocity_mps[:2])) / np.radians(rate)
            turn = f"turn {rate:g} deg/s (radius ~{radius:.0f} m)"
        else:
            turn = "straight line"
        eng = (
            f"hit t = {ic.intercept_time:.1f} s, miss {ic.miss_distance_m:.2f} m"
            if ic is not None and ic.intercept
            else "no intercept"
        )
        title = f"Target trajectory: {turn} | KF RMSE {pos_rmse:.1f} m | {eng}"
        fig = plot_scene_3d(
            result.config.radar.position_m,
            result.truth.positions,
            result.detection_positions,
            result.track.positions,
            interceptor=result.interceptor,
            scale_bar_m=config.visualization.scale_bar_m,
            title=title,
        )
        path = output_dir / f"trajectory_{name}.png"
        fig.savefig(path, dpi=dpi)
        paths.append(path)
        print(f"{name:9s} {rate:4.1f} deg/s -> KF RMSE {pos_rmse:6.1f} m | {eng}")
    return paths


def save_salvo_scene(base: SimulationConfig, output_dir: Path, dpi: int) -> list[Path]:
    """Render the multi-target salvo scene (``--salvo``)."""
    from simulation.salvo import run_salvo
    from visualization.plot_salvo import plot_salvo_3d

    result = run_salvo(SALVO_CONFIG, base)
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, eng in enumerate(result.engagements):
        e = eng.interceptor
        outcome = (
            f"hit t = {e.intercept_time:.1f} s, miss {e.miss_distance_m:.2f} m"
            if e.intercept
            else f"no intercept (miss {e.miss_distance_m:.0f} m)"
        )
        print(f"pair {i + 1}: target {i + 1} vs interceptor {i + 1} -> {outcome}, peak |a| {e.peak_lateral_accel_mps2:.1f} m/s^2")
    fig = plot_salvo_3d(result, base)
    path = output_dir / "scene_3d.png"
    fig.savefig(path, dpi=dpi)
    return [path]


def save_multi_track_scene(base: SimulationConfig, output_dir: Path, dpi: int) -> list[Path]:
    """Render the Phase B multi-tracker top-down scene (``--multi``)."""
    from estimation.multi_tracker import MultiTracker, majority_labels, rmse_by_label, swap_count
    from visualization.plot_multi import plot_multi_topdown

    truths = [simulate_target(t, base.time) for t in CROSSING_TRANSITS]
    rng = np.random.default_rng(base.seed)
    scans = RadarSimulator(base.radar, rng).simulate_multi(truths)
    tracker = MultiTracker(base.kalman, base.radar.position_m, base.radar.noise)
    result = tracker.run(scans)
    rmse = rmse_by_label(result, truths)
    swaps = swap_count(result)
    labels = majority_labels(result)
    print(f"scans: {result.n_scans}  tracks: {len(result.tracks)}  deleted: {len(result.deleted_track_ids)}  swaps: {swaps}")
    for ti, label in enumerate(labels):
        rmse_txt = f"{rmse[label]:.1f} m" if label is not None and label in rmse else "n/a"
        print(f"track {result.track_ids[ti]} -> target {label} (RMSE {rmse_txt})")
    output_dir.mkdir(parents=True, exist_ok=True)
    title = (f"Phase B multi-tracker: crossing transits | tracks {len(result.tracks)}, swaps {swaps} | "
             f"RMSE per target: {', '.join(f'{v:.1f} m' for v in rmse.values())}")
    fig = plot_multi_topdown(result, truths, scans, base, title=title)
    path = output_dir / "trajectory_topdown.png"
    fig.savefig(path, dpi=dpi)
    return [path]


def save_closed_loop_scene(base: SimulationConfig, output_dir: Path, dpi: int) -> list[Path]:
    """Render the Phase C closed-loop salvo scene (``--closed-loop``)."""
    from simulation.salvo import run_closed_loop_salvo
    from visualization.plot_salvo import plot_salvo_3d

    res = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, base)
    outcome = " | ".join(
        (f"target {res.assignment[i]} killed at t = {res.kill_times[res.assignment[i]]:.1f} s"
         if res.kill_times[res.assignment[i]] is not None else f"target {res.assignment[i]} survived")
        for i in range(len(res.engagements))
    )
    title = (f"Closed-loop salvo (Phase C): assignment {res.assignment}, {res.iterations} iterations | {outcome}")
    fig = plot_salvo_3d(res, base, title=title)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "scene_3d.png"
    fig.savefig(path, dpi=dpi)
    return [path]


def summarize(result: SimulationResult) -> str:
    """Human-readable run summary."""
    a, err = result.radar_arrays, result.errors
    det = a["detected"]
    meas_pos_err = np.linalg.norm(
        result.detection_positions - result.truth.interpolate(a["time"][det]).reshape(-1, 6)[:, :3], axis=1
    )
    settle = float(err.times[0]) + 10.0
    pos_rmse, vel_rmse = err.rmse(after_s=settle)
    final_true = result.truth.interpolate(err.times[-1])
    lines = [
        "=== Drone radar simulation ===",
        f"seed                     : {result.config.seed}",
        f"filter mode              : {result.config.kalman.mode}",
        f"truth samples            : {len(result.truth)} (dt = {result.config.time.dt_s} s)",
        f"radar scans / detections : {len(det)} / {int(det.sum())} ({100 * det.mean():.1f} %)",
        f"initial / final range    : {a['truth'][0, 0]:.1f} m / {a['truth'][-1, 0]:.1f} m",
        f"raw detection pos RMSE   : {np.sqrt(np.mean(meas_pos_err**2)):.2f} m",
        f"KF position RMSE (t>{settle:.0f}s): {pos_rmse:.2f} m",
        f"KF velocity RMSE (t>{settle:.0f}s): {vel_rmse:.3f} m/s",
        f"final position error     : {err.position_error_norm[-1]:.2f} m",
        f"final velocity estimate  : {np.round(result.track.velocities[-1], 2)} m/s "
        f"(true {np.round(final_true[3:], 2)})",
        f"mean NEES (6 dof, t>{settle:.0f}s): {np.mean(err.nees[err.times >= settle]):.2f}  (ideal ~6)",
    ]
    if result.interceptor is not None:
        ic = result.interceptor
        offset = ic.config.heading_offset_deg
        offset_txt = f", offset {offset:g} deg {ic.config.heading_offset_axis}" if offset else ""
        lines += [
            f"interceptor              : PN N={ic.config.nav_constant:g}, {ic.config.speed_mps:g} m/s"
            f"{offset_txt} from {tuple(np.round(ic.config.launch_position_m, 1).tolist())} m",
            f"engagement               : "
            + (
                f"hit at t = {ic.intercept_time:.2f} s, miss {ic.miss_distance_m:.2f} m, "
                f"peak |a| {ic.peak_lateral_accel_mps2:.1f}/{ic.config.max_lateral_accel_mps2:g} m/s^2"
                if ic.intercept
                else f"no hit, closest approach {ic.miss_distance_m:.1f} m at t <= "
                f"{ic.config.max_flight_time_s:g} s"
            ),
        ]
    return "\n".join(lines)


def save_plots(
    result: SimulationResult, output_dir: Path, dpi: int, scale_bar_m: float | None, pursuit_sweep: bool = False
) -> list[Path]:
    """Render and save the 3D scene and the metric plots."""
    from visualization.plot_3d import plot_scene_3d
    from visualization.plot_metrics import plot_metrics

    output_dir.mkdir(parents=True, exist_ok=True)
    fig3d = plot_scene_3d(
        result.config.radar.position_m,
        result.truth.positions,
        result.detection_positions,
        result.track.positions[result.track.updated],  # skip coast-only samples: their dead-reckoning drift would stretch the view
        interceptor=result.interceptor,
        scale_bar_m=scale_bar_m,
    )
    fig2d = plot_metrics(result.truth, result.track, result.radar_arrays, result.errors, interceptor=result.interceptor)
    paths = [output_dir / "scene_3d.png", output_dir / "metrics.png"]
    fig3d.savefig(paths[0], dpi=dpi)
    fig2d.savefig(paths[1], dpi=dpi)
    if pursuit_sweep:
        from visualization.plot_pursuit import plot_pursuit_sweep

        fig = plot_pursuit_sweep(
            result.config.target.initial_position_m, result.config.target.velocity_mps, result.config.interceptor
        )
        paths.append(output_dir / "pursuit_sweep.png")
        fig.savefig(paths[-1], dpi=dpi)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seed", type=int, default=None, help="override random seed")
    parser.add_argument("--filter", choices=["converted", "ekf"], default=None, help="override filter mode")
    parser.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    parser.add_argument("--output-dir", type=Path, default=None, help="where to save figures")
    parser.add_argument("--offset", type=float, default=None,
                        help="interceptor heading offset from the aim direction [deg]")
    parser.add_argument("--offset-axis", choices=["lateral", "vertical"], default=None,
                        help="plane of the heading offset")
    parser.add_argument("--chase", action="store_true",
                        help="tail-chase scenario: interceptor launches astern of the target")
    parser.add_argument("--sites", action="store_true",
                        help="render one 3D scene per named chase launch site (CHASE_START_SITES) instead of the full pipeline")
    parser.add_argument("--examples", action="store_true",
                        help="render one 3D scene per example target trajectory (TARGET_TURN_EXAMPLES) instead of the full pipeline")
    parser.add_argument("--salvo", action="store_true",
                        help="render the two-target salvo scene (SALVO_CONFIG) instead of the full pipeline")
    parser.add_argument("--multi", action="store_true",
                        help="run the Phase B multi-tracker on crossing transits (CROSSING_TRANSITS) instead of the full pipeline")
    parser.add_argument("--closed-loop", action="store_true",
                        help="run the Phase C closed-loop salvo (CLOSED_LOOP_SALVO_CONFIG) instead of the full pipeline")
    parser.add_argument("--sweep", action="store_true",
                        help="also save pursuit_sweep.png comparing heading offsets")
    args = parser.parse_args(argv)

    cfg = CHASE_CONFIG if args.chase else DEFAULT_CONFIG
    if args.seed is not None:
        cfg = dataclasses.replace(cfg, seed=args.seed)
    if args.filter is not None:
        cfg = dataclasses.replace(cfg, kalman=dataclasses.replace(cfg.kalman, mode=args.filter))
    if args.offset is not None or args.offset_axis is not None:
        cfg = dataclasses.replace(
            cfg,
            interceptor=dataclasses.replace(
                cfg.interceptor,
                heading_offset_deg=cfg.interceptor.heading_offset_deg if args.offset is None else args.offset,
                heading_offset_axis=cfg.interceptor.heading_offset_axis if args.offset_axis is None else args.offset_axis,
            ),
        )
    show = cfg.visualization.show and not args.no_show

    import matplotlib

    if not show:
        matplotlib.use("Agg")

    out = args.output_dir or (PROJECT_DIR / cfg.visualization.output_dir)
    if args.sites:
        # The study varies only the launch site on top of the chase
        # interceptor (offset 25 deg); an explicit --offset/--offset-axis
        # still wins.
        overrides = {}
        if args.offset is not None:
            overrides["heading_offset_deg"] = args.offset
        if args.offset_axis is not None:
            overrides["heading_offset_axis"] = args.offset_axis
        site_cfg = dataclasses.replace(cfg, interceptor=dataclasses.replace(CHASE_CONFIG.interceptor, **overrides))
        for p in save_launch_site_scenes(site_cfg, out, cfg.visualization.dpi):
            print(f"saved {p}")
        return 0

    if args.examples:
        for p in save_target_examples(cfg, out, cfg.visualization.dpi):
            print(f"saved {p}")
        return 0

    if args.salvo:
        for p in save_salvo_scene(cfg, out, cfg.visualization.dpi):
            print(f"saved {p}")
        return 0

    if args.multi:
        for p in save_multi_track_scene(cfg, out, cfg.visualization.dpi):
            print(f"saved {p}")
        return 0

    if args.closed_loop:
        for p in save_closed_loop_scene(cfg, out, cfg.visualization.dpi):
            print(f"saved {p}")
        return 0

    result = run(cfg)
    print(summarize(result))

    for p in save_plots(result, out, cfg.visualization.dpi, cfg.visualization.scale_bar_m, pursuit_sweep=args.sweep):
        print(f"saved {p}")

    if show:
        import matplotlib.pyplot as plt

        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
