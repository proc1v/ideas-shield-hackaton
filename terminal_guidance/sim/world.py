"""Closed-loop simulation runner connecting ArduCopterEmulator, Camera, Radar, and FSM."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Callable
import cv2
import numpy as np
import yaml

from onboard.frames import CameraIntrinsics, quat_from_nose_ned_vectors
from onboard.guidance.pn_guidance import GRAVITY_M_S2, TailsitterController
from onboard.mission_fsm import EolkaMissionFSM, MissionPhase
from onboard.radar_ekf import SphericalRadarEKFSimulator, build_spherical_radar_from_cfg
from onboard.vision.detector import BaseTargetDetector, ContrastSmallTargetDetector, Detection
from onboard.vision.tracker import BaseTargetTracker
from sim.arducopter_emu import ArduCopterEmulator
from sim.camera_renderer import NoseCameraRenderer, render_hud
from sim.dataset_logger import DatasetLogger
from sim.eolka_physics import EolkaParams
from sim.radar_sim import TacticalRadarSimulator
from sim.target_sim import TargetSimulator, TargetSpec


@dataclass
class SimulationRecord:
    time_s: float
    phase: str
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    target_pos_ned: np.ndarray
    target_vel_ned: np.ndarray
    range_m: float
    speed_kmh: float
    alt_m: float
    g_load: float
    los_rate_rad_s: float
    optical_locked: bool
    has_track: bool
    copter_rates: tuple[float, float, float]
    thrust_norm: float
    track_err_px: float


@dataclass
class SimulationResult:
    hit: bool
    cpa_m: float
    cpa_time_s: float
    assigned_target_id: int
    launch_range_m: float
    optical_lock_first_range_m: float
    optical_lock_pct_terminal: float
    max_speed_kmh: float
    max_g_load: float
    terminal_duration_s: float
    avg_step_ms: float
    records: list[SimulationRecord] = field(default_factory=list)


def _segment_cpa(
    m0: np.ndarray, m1: np.ndarray, t0: np.ndarray, t1: np.ndarray
) -> tuple[float, float]:
    """Continuous closest distance between linear segments m0->m1 and t0->t1 for s in [0,1]."""
    r0 = m0 - t0
    dr = (m1 - m0) - (t1 - t0)
    denom = float(np.dot(dr, dr))
    if denom < 1e-12:
        return float(np.linalg.norm(r0)), 0.0
    s = float(np.clip(-np.dot(r0, dr) / denom, 0.0, 1.0))
    return float(np.linalg.norm(r0 + s * dr)), s


def load_yaml(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_simulation(
    scenario_cfg: dict,
    camera_cfg: dict | None = None,
    eolka_cfg: dict | None = None,
    save_video_path: str | Path | None = None,
    save_dataset_dir: str | Path | None = None,
    detector: BaseTargetDetector | None = None,
    tracker: BaseTargetTracker | None = None,
    handover_range_m: float | None = None,
    radar_mode: str | None = None,
    ekf_mode: str | None = None,
    frame_callback: Callable[[np.ndarray, np.ndarray, dict], bool | None] | None = None,
) -> SimulationResult:
    root = Path(__file__).resolve().parent.parent
    cam_dict = camera_cfg or load_yaml(root / "configs/camera_infiray_640_9mm.yaml")
    if eolka_cfg is not None:
        eolka_dict = eolka_cfg
    elif "eolka_cfg" in scenario_cfg:
        eolka_dict = load_yaml(root / scenario_cfg["eolka_cfg"])
    else:
        eolka_dict = load_yaml(root / "configs/eolka_3kg.yaml")

    intr = CameraIntrinsics.from_dict(cam_dict)
    fps = float(cam_dict.get("fps", 60.0))
    dt = 1.0 / fps

    params = EolkaParams.from_dict(eolka_dict)
    seed = int(scenario_cfg.get("seed", 42))
    wind_ned = np.array(scenario_cfg.get("wind_ned", [0.0, 0.0, 0.0]), dtype=np.float64)

    # Targets
    target_specs = [
        TargetSpec(
            target_id=int(t["id"]),
            pos_ned=np.array(t["pos_ned"], dtype=np.float64),
            vel_ned=np.array(t["vel_ned"], dtype=np.float64),
            wingspan_m=float(t.get("wingspan_m", 2.2)),
            length_m=float(t.get("length_m", 1.5)),
            weave_amp_m_s=float(t.get("weave_amp_m_s", 0.0)),
            weave_freq_hz=float(t.get("weave_freq_hz", 0.0)),
            turn_rate_deg_s=float(t.get("turn_rate_deg_s", 0.0)),
            turn_segments=tuple(
                (float(seg[0]), float(seg[1])) for seg in t.get("turn_segments", ())
            ),
        )
        for t in scenario_cfg["targets"]
    ]
    target_sim = TargetSimulator(target_specs)

    # Radar
    radar_cfg = scenario_cfg.get("radar", {})
    eff_radar_mode = str(
        radar_mode if radar_mode is not None else radar_cfg.get("mode", "cartesian")
    )
    radar_sim: TacticalRadarSimulator | SphericalRadarEKFSimulator
    if eff_radar_mode == "spherical_ekf":
        radar_sim = build_spherical_radar_from_cfg(
            radar_cfg, ekf_mode_override=ekf_mode, seed=seed + 1
        )
    else:
        radar_sim = TacticalRadarSimulator(
            max_range_m=float(radar_cfg.get("max_range_m", 20000.0)),
            update_hz=float(radar_cfg.get("update_hz", 4.0)),
            sigma_pos_m=float(radar_cfg.get("sigma_pos_m", 12.0)),
            sigma_alt_m=float(radar_cfg.get("sigma_alt_m", 10.0)),
            sigma_vel_m_s=float(radar_cfg.get("sigma_vel_m_s", 2.0)),
            seed=seed + 1,
        )

    # Renderer
    vis_cfg = scenario_cfg.get("vision_env", {})
    renderer = NoseCameraRenderer(
        intrinsics=intr,
        enable_clouds=bool(vis_cfg.get("enable_clouds", True)),
        noise_std=float(vis_cfg.get("noise_std", 2.0)),
        seed=seed + 2,
    )

    # Emulator & initial state
    emu = ArduCopterEmulator(
        params=params,
        wind_ned=wind_ned,
        telemetry_delay_frames=int(scenario_cfg.get("telemetry_delay_frames", 1)),
        seed=seed,
    )

    init_cfg = scenario_cfg["interceptor"]
    pos0 = np.array(init_cfg.get("pos_ned", [0.0, 0.0, 0.0]), dtype=np.float64)
    vel0 = np.array(init_cfg.get("vel_ned", [0.0, 0.0, 0.0]), dtype=np.float64)
    if "nose_dir_ned" in init_cfg:
        q0 = quat_from_nose_ned_vectors(np.array(init_cfg["nose_dir_ned"], dtype=np.float64))
    else:
        q0 = np.array(init_cfg.get("q_ned_from_copter", [1.0, 0.0, 0.0, 0.0]), dtype=np.float64)
    emu.reset(
        pos_ned=pos0,
        vel_ned=vel0,
        q_ned_from_copter=q0,
        thrust_norm=float(init_cfg.get("thrust_norm", 0.0)),
    )

    # Onboard autonomy
    cruise_speed = float(init_cfg.get("cruise_speed_m_s", eolka_dict.get("cruise_speed_m_s", 105.0)))
    controller = TailsitterController(
        mass_kg=params.mass_kg,
        max_thrust_n=params.max_thrust_n,
        cn_alpha_s=params.cn_alpha_s,
        cd0_s=params.cd0_s,
        kp_att=float(eolka_dict.get("kp_att", 4.5)),
        kp_roll=float(eolka_dict.get("kp_roll", 3.0)),
        max_rate_rad_s=params.max_rate_rad_s,
    )
    start_phase = MissionPhase(scenario_cfg.get("start_phase", "STANDBY_RADAR"))
    assigned_id = scenario_cfg.get("assigned_track_id")
    cam_latency_s = float(scenario_cfg.get("camera_latency_s", 0.0))
    delay_frames = int(round(cam_latency_s * fps))
    drop_det_prob = float(scenario_cfg.get("drop_det_prob", 0.0))

    class _DropDetector(BaseTargetDetector):
        def __init__(self, inner: BaseTargetDetector, p_drop: float, rng_seed: int) -> None:
            self.inner = inner
            self.p_drop = p_drop
            self._rng = np.random.default_rng(rng_seed)

        def detect(
            self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None
        ) -> list[Detection]:
            if self.p_drop > 0.0 and self._rng.random() < self.p_drop:
                return []
            return self.inner.detect(frame_bgr, roi=roi)

    base_det: BaseTargetDetector = detector if detector is not None else ContrastSmallTargetDetector()
    if drop_det_prob > 0.0:
        base_det = _DropDetector(base_det, drop_det_prob, seed + 99)

    eff_handover_m = float(
        handover_range_m
        if handover_range_m is not None
        else scenario_cfg.get("handover_range_m", 1000.0)
    )
    fsm = EolkaMissionFSM(
        intrinsics=intr,
        controller=controller,
        detector=base_det,
        tracker=tracker,
        nav_gain=float(eolka_dict.get("pn_nav_gain", 4.0)),
        max_lat_accel_g=float(eolka_dict.get("max_lat_accel_g", 6.5)),
        cruise_speed_m_s=cruise_speed,
        handover_range_m=eff_handover_m,
        start_phase=start_phase,
        assigned_track_id=int(assigned_id) if assigned_id is not None else None,
        camera_latency_s=delay_frames * dt,
        max_off_boresight_deg=float(eolka_dict.get("max_off_boresight_deg", 0.0)),
        fov_bias_gain=float(eolka_dict.get("fov_bias_gain", 1.5)),
        los_omega_n=9.0 if cam_latency_s > 0.0 else 18.0,
    )
    frame_delay_q: deque[np.ndarray] = deque()

    # Optional video & dataset writers
    video_writer = None
    if save_video_path is not None:
        vp = Path(save_video_path)
        vp.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(vp), fourcc, fps, (intr.width, intr.height))
        if not video_writer.isOpened():
            avi_path = vp.with_suffix(".avi")
            video_writer = cv2.VideoWriter(
                str(avi_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (intr.width, intr.height)
            )

    dataset_logger = (
        DatasetLogger(save_dataset_dir, intr.width, intr.height)
        if save_dataset_dir is not None
        else None
    )

    max_time_s = float(scenario_cfg.get("max_time_s", 60.0))
    hit_radius_m = float(scenario_cfg.get("hit_radius_m", 1.2))
    n_steps = int(max_time_s * fps)

    records: list[SimulationRecord] = []
    min_cpa_m = float("inf")
    cpa_time_s = 0.0
    prev_dist = float("inf")
    approaching_close = False
    first_lock_range = float("nan")
    terminal_frames = 0
    terminal_locked_frames = 0
    terminal_start_s: float | None = None
    launch_range_m = 0.0
    step_times_ms: list[float] = []

    for _ in range(n_steps):
        t_wall0 = time.perf_counter()
        telem = emu.get_telemetry()
        t_now = telem.time_s

        # 1. Poll radar & feed onboard FSM
        tracks, _ = radar_sim.poll(t_now, target_sim)
        if tracks:
            fsm.update_radar(tracks)

        # 2. Render camera frame from TRUE interceptor pose
        true_state = emu.physics.state
        render_out = renderer.render(
            cam_pos_ned=true_state.pos_ned,
            q_ned_from_copter=true_state.q_ned_from_copter,
            target_sim=target_sim,
        )
        if dataset_logger is not None:
            dataset_logger.log_frame(
                render_out.frame_bgr,
                render_out.truths,
                t_now,
                true_state.q_ned_from_copter,
                true_state.pos_ned,
                true_state.vel_ned,
            )

        # 3. Step onboard autonomy using ONLY noisy telemetry + (optionally delayed) camera image
        frame_delay_q.append(render_out.frame_bgr)
        if len(frame_delay_q) > delay_frames:
            frame_for_onboard = frame_delay_q.popleft()
        else:
            frame_for_onboard = frame_delay_q[0]

        dbg = fsm.step(
            time_s=t_now,
            dt=dt,
            pos_ned=telem.pos_ned,
            vel_ned=telem.vel_ned,
            q_ned_from_copter=telem.q_ned_from_copter,
            omega_copter=telem.omega_copter,
            frame_bgr=frame_for_onboard,
        )
        step_times_ms.append((time.perf_counter() - t_wall0) * 1000.0)

        # Track ground-truth target for evaluation ONLY
        eval_id = (
            dbg.assigned_track_id
            if dbg.assigned_track_id is not None
            else target_specs[0].target_id
        )
        tgt_true = target_sim.get_target(eval_id)
        tgt_pos_prev = tgt_true.pos_ned.copy()
        m_pos_prev = true_state.pos_ned.copy()

        # 4. Advance physics & targets
        if dbg.phase == MissionPhase.STANDBY_RADAR:
            # Pad hold before launch
            target_sim.step(dt)
            emu.physics.state.time_s += dt
            sub_traj = [(emu.physics.state.time_s, emu.physics.state.pos_ned.copy())]
            # Refresh telemetry timestamp while waiting on pad
            emu.reset(
                pos_ned=pos0,
                vel_ned=np.zeros(3),
                q_ned_from_copter=q0,
                thrust_norm=0.0,
                time_s=emu.physics.state.time_s,
            )
        else:
            _, sub_traj = emu.step_set_attitude_target(
                dbg.cmd.body_roll_rate,
                dbg.cmd.body_pitch_rate,
                dbg.cmd.body_yaw_rate,
                dbg.cmd.thrust_norm,
                dt,
            )
            target_sim.step(dt)

        # Continuous sub-step CPA over [t_now, t_now + dt]
        tgt_pos_next = tgt_true.pos_ned.copy()
        n_sub = len(sub_traj)
        prev_m = m_pos_prev
        prev_t = tgt_pos_prev
        for idx, (t_sub, m_sub) in enumerate(sub_traj, start=1):
            frac = idx / max(1, n_sub)
            t_interp = tgt_pos_prev + frac * (tgt_pos_next - tgt_pos_prev)
            seg_d, s_frac = _segment_cpa(prev_m, m_sub, prev_t, t_interp)
            if seg_d < min_cpa_m:
                min_cpa_m = seg_d
                cpa_time_s = t_sub - (1.0 - s_frac) * (dt / max(1, n_sub))
            prev_m = m_sub
            prev_t = t_interp

        dist_now = float(np.linalg.norm(emu.physics.state.pos_ned - tgt_true.pos_ned))
        speed_kmh = float(np.linalg.norm(emu.physics.state.vel_ned)) * 3.6
        alt_m = -float(emu.physics.state.pos_ned[2])
        g_load = float(np.linalg.norm(emu.physics.state.specific_force_copter)) / GRAVITY_M_S2

        # Metrics bookkeeping
        if dbg.phase in (MissionPhase.OPTICAL_HANDOVER, MissionPhase.TERMINAL_OPTICAL_PN):
            if terminal_start_s is None:
                terminal_start_s = t_now
            terminal_frames += 1
            if dbg.tracker_out is not None and dbg.tracker_out.locked:
                terminal_locked_frames += 1
                if np.isnan(first_lock_range):
                    first_lock_range = dist_now

        truth_match = next(
            (tr for tr in render_out.truths if tr.target_id == eval_id), None
        )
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
                time_s=t_now,
                phase=dbg.phase.value,
                pos_ned=emu.physics.state.pos_ned.copy(),
                vel_ned=emu.physics.state.vel_ned.copy(),
                target_pos_ned=tgt_true.pos_ned.copy(),
                target_vel_ned=tgt_true.vel_ned.copy(),
                range_m=dist_now,
                speed_kmh=speed_kmh,
                alt_m=alt_m,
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
                "phase": dbg.phase.value,
                "raw_phase": dbg.phase.value,
                "time_s": t_now,
                "range_m": dist_now,
                "vc_m_s": dbg.vc_est_m_s,
                "speed_kmh": speed_kmh,
                "alt_m": alt_m,
                "g_load": g_load,
                "roi": dbg.roi,
                "cue_uv": dbg.cue_uv,
                "detections": dbg.detections,
                "handover_range_m": fsm.handover_range_m,
                "radar_mode": eff_radar_mode,
                "pos_ned": emu.physics.state.pos_ned.copy(),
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

        # Terminate shortly after CPA, direct impact, or user quit
        if dist_now < 45.0:
            approaching_close = True
        if (
            user_stop
            or min_cpa_m <= hit_radius_m
            or (approaching_close and dist_now > prev_dist + 2.0 and dist_now > 15.0)
        ):
            launch_range_m = float(np.linalg.norm(emu.physics.state.pos_ned - pos0))
            break
        prev_dist = dist_now

    if video_writer is not None:
        video_writer.release()
    if dataset_logger is not None:
        dataset_logger.close()

    if launch_range_m == 0.0 and records:
        launch_range_m = float(np.linalg.norm(records[-1].pos_ned - pos0))

    max_speed = max((r.speed_kmh for r in records), default=0.0)
    max_g = max((r.g_load for r in records), default=1.0)
    lock_pct = (
        100.0 * terminal_locked_frames / max(1, terminal_frames)
        if terminal_frames > 0
        else 0.0
    )
    term_dur = (records[-1].time_s - terminal_start_s) if (terminal_start_s is not None and records) else 0.0
    assigned_final = (
        fsm.assigned_track_id if fsm.assigned_track_id is not None else target_specs[0].target_id
    )

    return SimulationResult(
        hit=bool(min_cpa_m <= hit_radius_m),
        cpa_m=float(min_cpa_m),
        cpa_time_s=float(cpa_time_s),
        assigned_target_id=int(assigned_final),
        launch_range_m=float(launch_range_m),
        optical_lock_first_range_m=float(first_lock_range),
        optical_lock_pct_terminal=float(lock_pct),
        max_speed_kmh=float(max_speed),
        max_g_load=float(max_g),
        terminal_duration_s=float(term_dur),
        avg_step_ms=float(np.mean(step_times_ms)) if step_times_ms else 0.0,
        records=records,
    )
