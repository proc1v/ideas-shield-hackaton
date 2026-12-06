"""Closed-loop autonomous intercept runner on REAL ArduPlane QuadPlane Tailsitter SITL."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import time
from typing import Callable
import cv2
import numpy as np

from eval.plotting import save_trajectory_and_telemetry_plots
from onboard.frames import (
    CameraIntrinsics,
    R_COPTER_FROM_NOSE,
    rotmat_to_quat,
    quat_to_rotmat,
)
from onboard.guidance.pn_guidance import GRAVITY_M_S2, TailsitterController
from onboard.mavlink_bridge import MavlinkBridge
from onboard.mission_fsm import EolkaMissionFSM, MissionPhase
from onboard.radar_ekf import SphericalRadarEKFSimulator, build_spherical_radar_from_cfg
from onboard.vision.detector import BaseTargetDetector
from onboard.vision.tracker import BaseTargetTracker
from sim.camera_renderer import NoseCameraRenderer, render_hud
from sim.p1sun_json_sitl import P1SunJsonSitlServer
from sim.radar_sim import TacticalRadarSimulator
from sim.target_sim import TargetSimulator, TargetSpec
from sim.world import SimulationRecord, SimulationResult, _segment_cpa, load_yaml


@dataclass
class ArduPlaneSitlResult:
    sim_result: SimulationResult
    transition_done: bool
    echelon_reached: bool
    max_alt_m: float
    modes_visited: list[str]
    time_to_echelon_s: float


def run_arduplane_sitl_mission(
    target_alt_m: float = 750.0,
    target_speed_kmh: float = 170.0,
    crossing_deg: float = 90.0,
    pass_x_m: float = 550.0,
    wind_ned: tuple[float, float, float] = (0.0, 0.0, 0.0),
    speedup: int = 2,
    camera_latency_s: float = 0.033,
    seed: int = 42,
    save_video_path: str | Path | None = None,
    save_plots_dir: str | Path | None = None,
    name: str = "arduplane_sitl",
    container_name: str = "p1sun_sitl_run",
    handover_range_m: float = 1000.0,
    radar_mode: str = "cartesian",
    ekf_mode: str = "ekf",
    target_turn_rate_deg_s: float = 0.0,
    detector: BaseTargetDetector | None = None,
    tracker: BaseTargetTracker | None = None,
    frame_callback: Callable[[np.ndarray, np.ndarray, dict], bool | None] | None = None,
) -> ArduPlaneSitlResult:
    root = Path(__file__).resolve().parent.parent
    cam_dict = load_yaml(root / "configs/camera_infiray_640_9mm.yaml")
    intr = CameraIntrinsics.from_dict(cam_dict)
    fps = float(cam_dict.get("fps", 60.0))
    dt_sim_tick = 1.0 / fps

    # Construct Molniya target approaching upstream so launch -> echelon -> perpendicular intercept occurs at ~400-1000m
    tgt_speed = target_speed_kmh / 3.6
    heading_rad = np.radians(crossing_deg)
    vel_tgt = np.array(
        [tgt_speed * np.cos(heading_rad), tgt_speed * np.sin(heading_rad), 0.0],
        dtype=np.float64,
    )
    p_cross = np.array([pass_x_m, 0.0, -target_alt_m], dtype=np.float64)
    p_start = p_cross - vel_tgt * 22.0

    target_sim = TargetSimulator(
        [
            TargetSpec(
                target_id=1,
                pos_ned=p_start,
                vel_ned=vel_tgt,
                wingspan_m=2.2,
                length_m=1.5,
                turn_rate_deg_s=float(target_turn_rate_deg_s),
            )
        ]
    )
    radar_sim: TacticalRadarSimulator | SphericalRadarEKFSimulator
    if radar_mode == "spherical_ekf":
        radar_sim = build_spherical_radar_from_cfg(
            {"ekf_mode": ekf_mode, "process_noise_psd": 1.5},
            seed=seed + 1,
        )
    else:
        radar_sim = TacticalRadarSimulator(
            max_range_m=20000.0,
            update_hz=4.0,
            sigma_pos_m=12.0,
            sigma_alt_m=10.0,
            sigma_vel_m_s=2.0,
            seed=seed + 1,
        )
    renderer = NoseCameraRenderer(
        intrinsics=intr, enable_clouds=True, noise_std=2.0, seed=seed + 2
    )

    controller = TailsitterController(
        mass_kg=3.0,
        max_thrust_n=132.0,
        cn_alpha_s=0.275,
        cd0_s=0.0050,
        kp_att=3.2,
        kp_roll=1.0,
        max_rate_rad_s=3.5,
        firmware_mode="arduplane_tailsitter",
    )
    fsm = EolkaMissionFSM(
        intrinsics=intr,
        controller=controller,
        detector=detector,
        tracker=tracker,
        nav_gain=4.5,
        max_lat_accel_g=9.0,
        cruise_speed_m_s=115.0,      # ~380-400 km/h under prop rolloff
        launch_clearance_m=28.0,
        vertical_boost_s=3.5,
        handover_range_m=float(handover_range_m),
        firmware_mode="arduplane_tailsitter",
        camera_latency_s=camera_latency_s,
        max_off_boresight_deg=15.0,
        fov_bias_gain=0.60,
        los_omega_n=8.5,
    )

    video_writer = None
    if save_video_path is not None:
        vp = Path(save_video_path)
        vp.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(
            str(vp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (intr.width, intr.height)
        )

    env = dict(os.environ)
    if "DOCKER_HOST" not in env:
        colima_sock = Path.home() / ".colima/default/docker.sock"
        if colima_sock.exists():
            env["DOCKER_HOST"] = f"unix://{colima_sock}"
    subprocess.run(["docker", "rm", "-f", container_name], env=env, capture_output=True)

    srv = P1SunJsonSitlServer(
        listen_port=9002, wind_ned=np.array(wind_ned, dtype=np.float64)
    )
    srv.start()

    proc = subprocess.Popen(
        [
            "docker",
            "run",
            "--rm",
            "--platform",
            "linux/amd64",
            "-p",
            "5760:5760",
            "--name",
            container_name,
            "eolka-arduplane-sitl",
            "--model",
            "JSON:192.168.5.2",
            "--home",
            "50.0,-2.0,0,0",
            "--defaults",
            "/sitl/p1sun_quadplane_tailsitter.parm",
            "--speedup",
            str(int(speedup)),
            "--wipe",
            "--serial0",
            "tcp:0.0.0.0:5760",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    records: list[SimulationRecord] = []
    modes_visited: list[str] = []
    min_cpa_m = float("inf")
    cpa_time_s = 0.0
    first_lock_range = float("nan")
    terminal_frames = 0
    terminal_locked_frames = 0
    terminal_start_s: float | None = None
    time_to_echelon_s = float("nan")
    max_alt_m = 0.0
    step_times_ms: list[float] = []
    frame_delay_q: deque[tuple[float, np.ndarray]] = deque()

    try:
        bridge = MavlinkBridge("tcp:127.0.0.1:5760")
        bridge.connect(timeout_s=30.0)
        bridge.wait_ready(timeout_s=40.0)
        bridge.set_mode("QHOVER", wait_s=5.0)
        bridge.arm(force=True, wait_s=5.0)

        snap0 = srv.get_snapshot()
        prev_sim_t = snap0.time_s
        mission_t0 = snap0.time_s
        srv.drain_substeps()

        prev_dist = float("inf")
        approaching_close = False
        armed_guided = False
        in_forward_qacro = False
        max_sim_duration_s = 50.0

        while True:
            bridge.poll_telemetry()
            if bridge.flight_mode not in modes_visited:
                modes_visited.append(bridge.flight_mode)

            snap = srv.get_snapshot()
            dt_sim = snap.time_s - prev_sim_t
            if dt_sim < dt_sim_tick * 0.85:
                time.sleep(0.002)
                continue
            prev_sim_t = snap.time_s
            t_rel = snap.time_s - mission_t0

            if t_rel > max_sim_duration_s:
                break

            # Advance Molniya target strictly synchronized to ArduPlane simulation clock
            tgt_true = target_sim.get_target(1)
            tgt_pos_prev = tgt_true.pos_ned.copy()
            target_sim.step(dt_sim)
            tgt_pos_next = tgt_true.pos_ned.copy()

            # Compute continuous sub-step CPA across all 500 Hz physics steps since last tick
            substeps = srv.drain_substeps()
            if substeps and fsm.phase != MissionPhase.STANDBY_RADAR:
                n_sub = len(substeps)
                prev_m = substeps[0][1]
                prev_t = tgt_pos_prev
                for idx, (t_sub, m_sub) in enumerate(substeps, start=1):
                    frac = idx / max(1, n_sub)
                    t_interp = tgt_pos_prev + frac * (tgt_pos_next - tgt_pos_prev)
                    seg_d, s_frac = _segment_cpa(prev_m, m_sub, prev_t, t_interp)
                    if seg_d < min_cpa_m:
                        min_cpa_m = seg_d
                        cpa_time_s = (t_sub - mission_t0) - (1.0 - s_frac) * (dt_sim / max(1, n_sub))
                    prev_m = m_sub
                    prev_t = t_interp

            # Poll tactical radar
            tracks, _ = radar_sim.poll(t_rel, target_sim)
            if tracks:
                fsm.update_radar(tracks)

            # Render nose camera from TRUE ArduPlane FW attitude (converted to copter-style wrapper for renderer)
            # NoseCameraRenderer expects q_ned_from_copter where Nose = R_ned_from_copter @ R_COPTER_FROM_NOSE.
            # Since q_ned_from_fw IS R_ned_from_nose, q_equiv = q_ned_from_fw @ R_NOSE_FROM_COPTER!
            q_render_equiv = rotmat_to_quat(
                quat_to_rotmat(snap.q_ned_from_fw) @ R_COPTER_FROM_NOSE.T
            )
            render_out = renderer.render(
                cam_pos_ned=snap.pos_ned,
                q_ned_from_copter=q_render_equiv,
                target_sim=target_sim,
            )
            frame_delay_q.append((t_rel, render_out.frame_bgr))
            while len(frame_delay_q) > 1 and (t_rel - frame_delay_q[1][0]) >= camera_latency_s:
                frame_delay_q.popleft()
            frame_capture_t, frame_for_onboard = frame_delay_q[0]

            # Step onboard FSM using MAVLink telemetry ONLY
            t_wall0 = time.perf_counter()
            dbg = fsm.step(
                time_s=t_rel,
                dt=dt_sim,
                pos_ned=bridge.pos_ned,
                vel_ned=bridge.vel_ned,
                q_ned_from_copter=bridge.q_ned_from_copter,
                omega_copter=bridge.omega_copter,
                frame_bgr=frame_for_onboard,
                frame_time_s=frame_capture_t,
            )
            step_times_ms.append((time.perf_counter() - t_wall0) * 1000.0)

            # Drive real ArduPlane SITL via MAVLink according to FSM phase
            if dbg.phase == MissionPhase.STANDBY_RADAR:
                bridge.send_rc_override(ch1=1500, ch2=1500, ch3=1000, ch4=1500)
            elif dbg.phase == MissionPhase.VERTICAL_LAUNCH:
                if bridge.flight_mode != "QHOVER":
                    bridge.set_mode("QHOVER", wait_s=1.0)
                bridge.send_rc_override(ch1=1500, ch2=1500, ch3=1980, ch4=1500)
            else:
                if not armed_guided:
                    bridge.clear_rc_override()
                    bridge.set_mode("GUIDED", wait_s=2.0)
                    armed_guided = True

                spd_now = float(np.linalg.norm(bridge.vel_ned))
                R_br = quat_to_rotmat(bridge.q_ned_from_copter)
                pitch_deg_now = float(np.degrees(np.arcsin(np.clip(-R_br[2, 0], -1.0, 1.0))))
                if (
                    dbg.phase == MissionPhase.TERMINAL_OPTICAL_PN
                    or (spd_now >= 65.0 and pitch_deg_now < 60.0)
                ):
                    in_forward_qacro = True

                if in_forward_qacro:
                    bridge.send_acro_rates_rc(dbg.cmd)
                    if bridge.flight_mode != "QACRO":
                        bridge.set_mode("QACRO", wait_s=0.15)
                else:
                    bridge.send_attitude_target(
                        dbg.cmd, use_quaternion=True, use_yaw_rate_ff=False
                    )

            alt_now = -float(snap.pos_ned[2])
            max_alt_m = max(max_alt_m, alt_now)
            if np.isnan(time_to_echelon_s) and fsm.echelon_reached:
                time_to_echelon_s = t_rel

            dist_now = float(np.linalg.norm(snap.pos_ned - tgt_true.pos_ned))
            speed_kmh = float(np.linalg.norm(snap.vel_ned)) * 3.6
            g_load = float(np.linalg.norm(snap.specific_force_fw)) / GRAVITY_M_S2

            if dbg.phase in (MissionPhase.OPTICAL_HANDOVER, MissionPhase.TERMINAL_OPTICAL_PN):
                if terminal_start_s is None:
                    terminal_start_s = t_rel
                terminal_frames += 1
                if dbg.tracker_out is not None and dbg.tracker_out.locked:
                    terminal_locked_frames += 1
                    if np.isnan(first_lock_range):
                        first_lock_range = dist_now

            truth_match = render_out.truths[0] if render_out.truths else None
            track_err_px = float("nan")
            if (
                dbg.tracker_out is not None
                and dbg.tracker_out.has_track
                and truth_match is not None
                and truth_match.in_frame
            ):
                track_err_px = float(
                    np.hypot(
                        dbg.tracker_out.u - truth_match.u,
                        dbg.tracker_out.v - truth_match.v,
                    )
                )

            records.append(
                SimulationRecord(
                    time_s=t_rel,
                    phase=dbg.phase.value,
                    pos_ned=snap.pos_ned.copy(),
                    vel_ned=snap.vel_ned.copy(),
                    target_pos_ned=tgt_true.pos_ned.copy(),
                    target_vel_ned=tgt_true.vel_ned.copy(),
                    range_m=dist_now,
                    speed_kmh=speed_kmh,
                    alt_m=alt_now,
                    g_load=g_load,
                    los_rate_rad_s=dbg.los_rate_rad_s,
                    optical_locked=bool(dbg.tracker_out and dbg.tracker_out.locked),
                    has_track=bool(dbg.tracker_out and dbg.tracker_out.has_track),
                    copter_rates=(
                        dbg.cmd.body_roll_rate,
                        dbg.cmd.body_pitch_rate,
                        dbg.cmd.body_yaw_rate,
                    ),
                    thrust_norm=dbg.cmd.thrust_norm,
                    track_err_px=track_err_px,
                )
            )

            user_stop = False
            if video_writer is not None or frame_callback is not None:
                hud_dict = {
                    "phase": f"AP:{bridge.flight_mode}/{dbg.phase.value}",
                    "raw_phase": dbg.phase.value,
                    "time_s": t_rel,
                    "range_m": dist_now,
                    "vc_m_s": dbg.vc_est_m_s,
                    "speed_kmh": speed_kmh,
                    "alt_m": alt_now,
                    "g_load": g_load,
                    "roi": dbg.roi,
                    "cue_uv": dbg.cue_uv,
                    "detections": dbg.detections,
                    "handover_range_m": fsm.handover_range_m,
                    "radar_mode": radar_mode,
                    "pos_ned": snap.pos_ned.copy(),
                    "target_pos_ned": tgt_true.pos_ned.copy(),
                    "all_targets_ned": [
                        (t.target_id, t.pos_ned.copy()) for t in target_sim.all_targets()
                    ],
                    "track_uv": (
                        (dbg.tracker_out.u, dbg.tracker_out.v)
                        if dbg.tracker_out and dbg.tracker_out.has_track
                        else None
                    ),
                    "optical_locked": bool(dbg.tracker_out and dbg.tracker_out.locked),
                    "copter_rates": (
                        dbg.cmd.body_roll_rate,
                        dbg.cmd.body_pitch_rate,
                        dbg.cmd.body_yaw_rate,
                    ),
                    "thrust_norm": dbg.cmd.thrust_norm,
                    "los_rate_deg_s": np.degrees(dbg.los_rate_rad_s),
                }
                hud_img = render_hud(render_out.frame_bgr, hud_dict)
                if video_writer is not None:
                    video_writer.write(hud_img)
                if frame_callback is not None:
                    if frame_callback(render_out.frame_bgr, hud_img, hud_dict) is False:
                        user_stop = True

            if dist_now < 250.0:
                approaching_close = True
            if (
                user_stop
                or min_cpa_m <= 1.5
                or (approaching_close and dist_now > min_cpa_m + 20.0)
            ):
                break
            prev_dist = dist_now
    finally:
        if video_writer is not None:
            video_writer.release()
        subprocess.run(["docker", "rm", "-f", container_name], env=env, capture_output=True)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv.stop()

    max_speed = max((r.speed_kmh for r in records), default=0.0)
    max_g = max((r.g_load for r in records), default=1.0)
    lock_pct = (
        100.0 * terminal_locked_frames / max(1, terminal_frames)
        if terminal_frames > 0
        else 0.0
    )
    term_dur = (
        (records[-1].time_s - terminal_start_s)
        if (terminal_start_s is not None and records)
        else 0.0
    )
    launch_range = float(np.linalg.norm(records[-1].pos_ned)) if records else 0.0

    sim_res = SimulationResult(
        hit=bool(min_cpa_m <= 1.5),
        cpa_m=float(min_cpa_m),
        cpa_time_s=float(cpa_time_s),
        assigned_target_id=1,
        launch_range_m=launch_range,
        optical_lock_first_range_m=float(first_lock_range),
        optical_lock_pct_terminal=float(lock_pct),
        max_speed_kmh=float(max_speed),
        max_g_load=float(max_g),
        terminal_duration_s=float(term_dur),
        avg_step_ms=float(np.mean(step_times_ms)) if step_times_ms else 0.0,
        records=records,
    )

    if save_plots_dir is not None and records:
        save_trajectory_and_telemetry_plots(sim_res, save_plots_dir, title=name)

    return ArduPlaneSitlResult(
        sim_result=sim_res,
        transition_done=fsm.transition_done,
        echelon_reached=fsm.echelon_reached,
        max_alt_m=float(max_alt_m),
        modes_visited=modes_visited,
        time_to_echelon_s=float(time_to_echelon_s),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run real ArduPlane QuadPlane Tailsitter SITL mission")
    parser.add_argument("--alt", type=float, default=700.0)
    parser.add_argument("--tgt-speed-kmh", type=float, default=170.0)
    parser.add_argument("--cross-deg", type=float, default=90.0)
    parser.add_argument("--pass-x", type=float, default=550.0)
    parser.add_argument("--speedup", type=int, default=2)
    parser.add_argument("--name", default="arduplane_perp_700")
    parser.add_argument("--radar-mode", choices=("cartesian", "spherical_ekf"), default="cartesian")
    parser.add_argument("--ekf-mode", choices=("ekf", "converted"), default="ekf")
    parser.add_argument("--turn-rate-deg-s", type=float, default=0.0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--save-plots", action="store_true")
    args = parser.parse_args()

    out_dir = Path("outputs/arduplane_sitl") / args.name
    res = run_arduplane_sitl_mission(
        target_alt_m=args.alt,
        target_speed_kmh=args.tgt_speed_kmh,
        crossing_deg=args.cross_deg,
        pass_x_m=args.pass_x,
        speedup=args.speedup,
        radar_mode=args.radar_mode,
        ekf_mode=args.ekf_mode,
        target_turn_rate_deg_s=args.turn_rate_deg_s,
        save_video_path=(out_dir / "hud_camera.mp4") if args.save_video else None,
        save_plots_dir=out_dir if args.save_plots else None,
        name=args.name,
    )
    sr = res.sim_result
    print("=" * 64)
    print(f"Real ArduPlane SITL Mission: {args.name}")
    print(f"  Outcome:             {'HIT' if sr.hit else 'MISS'}")
    print(f"  CPA Miss Distance:   {sr.cpa_m:.3f} m (at t={sr.cpa_time_s:.2f} s)")
    print(f"  ArduPlane Modes:     {' -> '.join(res.modes_visited)}")
    print(f"  Transition Done:     {res.transition_done}")
    print(f"  Echelon Reached:     {res.echelon_reached} (max alt {res.max_alt_m:.1f} m, t={res.time_to_echelon_s:.2f} s)")
    print(f"  Optical Lock Range:  {sr.optical_lock_first_range_m:.1f} m ({sr.optical_lock_pct_terminal:.1f}%)")
    print(f"  Max Speed:           {sr.max_speed_kmh:.1f} km/h")
    print(f"  Max G-load:          {sr.max_g_load:.2f} g")
    print("=" * 64)


if __name__ == "__main__":
    main()
