"""Onboard Sim-to-Real mission state machine (Ground launch -> Echelon -> Optical PN)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import numpy as np

from onboard.frames import (
    CameraIntrinsics,
    FirmwareMode,
    R_ned_from_nose_mode,
    ned_dir_to_pixel,
)
from onboard.guidance.los_estimator import ImuHistoryBuffer, InertialLosEstimator
from onboard.guidance.pn_guidance import (
    G_NED,
    GRAVITY_M_S2,
    GuidanceCommand,
    TailsitterController,
    compute_pn_accel,
)
from onboard.pip_solver import select_best_target, solve_intercept
from onboard.vision.detector import BaseTargetDetector, ContrastSmallTargetDetector, Detection
from onboard.vision.tracker import BaseTargetTracker, OpticalTracker, TrackerOutput
from sim.radar_sim import RadarTrack


class MissionPhase(str, Enum):
    STANDBY_RADAR = "STANDBY_RADAR"
    VERTICAL_LAUNCH = "VERTICAL_LAUNCH"
    TRANSITION_MIDCOURSE = "TRANSITION_MIDCOURSE"
    OPTICAL_HANDOVER = "OPTICAL_HANDOVER"
    TERMINAL_OPTICAL_PN = "TERMINAL_OPTICAL_PN"
    IMPACT = "IMPACT"
    ABORT = "ABORT"


@dataclass
class MissionStepDebug:
    phase: MissionPhase
    assigned_track_id: int | None
    roi: tuple[int, int, int, int] | None
    cue_uv: tuple[float, float] | None
    tracker_out: TrackerOutput | None
    los_rate_rad_s: float
    vc_est_m_s: float
    range_est_m: float
    cmd: GuidanceCommand
    detections: list[Detection] = field(default_factory=list)


class EolkaMissionFSM:
    """Autonomous mission manager strictly decoupled from simulation ground truth."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        controller: TailsitterController | None = None,
        detector: BaseTargetDetector | None = None,
        tracker: BaseTargetTracker | None = None,
        nav_gain: float = 4.0,
        max_lat_accel_g: float = 6.5,
        cruise_speed_m_s: float = 105.0,
        launch_clearance_m: float = 45.0,
        vertical_boost_s: float = 1.8,
        handover_range_m: float = 1000.0,
        start_phase: MissionPhase = MissionPhase.STANDBY_RADAR,
        assigned_track_id: int | None = None,
        firmware_mode: FirmwareMode = "arducopter_90deg",
        camera_latency_s: float = 0.0,
        max_off_boresight_deg: float = 0.0,
        fov_bias_gain: float = 1.5,
        los_omega_n: float = 18.0,
    ) -> None:
        self.intr = intrinsics
        self.firmware_mode: FirmwareMode = firmware_mode
        self.camera_latency_s = float(max(0.0, camera_latency_s))
        self.max_off_boresight_deg = float(max_off_boresight_deg)
        self.fov_bias_gain = float(fov_bias_gain)

        self.controller = controller or TailsitterController(firmware_mode=firmware_mode)
        self.controller.firmware_mode = firmware_mode
        self.detector = detector or ContrastSmallTargetDetector()
        self.tracker: BaseTargetTracker = tracker or OpticalTracker(
            intrinsics=intrinsics, firmware_mode=firmware_mode
        )
        self.los_est = InertialLosEstimator(
            intrinsics=intrinsics,
            omega_n=los_omega_n,
            zeta=0.90,
            firmware_mode=firmware_mode,
        )
        self.imu_buf = ImuHistoryBuffer()

        self.nav_gain = float(nav_gain)
        self.max_lat_accel_g = float(max_lat_accel_g)
        self.cruise_speed_m_s = float(cruise_speed_m_s)
        self.launch_clearance_m = float(launch_clearance_m)
        self.vertical_boost_s = float(vertical_boost_s)
        self.handover_range_m = float(handover_range_m)

        self.phase = start_phase
        self.assigned_track_id = assigned_track_id
        self._launch_time_s: float | None = None
        self._radar_tracks: dict[int, RadarTrack] = {}
        self._target_vel_handover: np.ndarray | None = None
        self.transition_done: bool = start_phase in (
            MissionPhase.OPTICAL_HANDOVER,
            MissionPhase.TERMINAL_OPTICAL_PN,
        )
        self.echelon_reached: bool = False
        self._v_hat_obs: np.ndarray | None = None
        self._last_thrust_norm: float = 0.7

    def update_radar(self, tracks: list[RadarTrack]) -> None:
        for tr in tracks:
            self._radar_tracks[tr.track_id] = tr

    def _propagated_track_pos(self, tr: RadarTrack, time_s: float) -> np.ndarray:
        dt_prop = max(0.0, time_s - tr.timestamp_s)
        return tr.pos_ned + tr.vel_ned * dt_prop

    def step(
        self,
        time_s: float,
        dt: float,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        omega_copter: np.ndarray,
        frame_bgr: np.ndarray,
        frame_time_s: float | None = None,
    ) -> MissionStepDebug:
        alt_m = -float(pos_ned[2])
        speed = float(np.linalg.norm(vel_ned))
        if self.firmware_mode == "arduplane_tailsitter":
            nose_now = R_ned_from_nose_mode(q_ned_from_copter, self.firmware_mode)[:, 0]
            v_gps_hat = vel_ned / max(speed, 1.0)
            if self._v_hat_obs is None or speed < 25.0:
                self._v_hat_obs = v_gps_hat.copy()
            else:
                rho_obs = 1.225 * np.exp(-max(0.0, alt_m) / 8500.0)
                q_bar_obs = 0.5 * rho_obs * speed * speed
                t_eff_obs = (
                    max(0.3, self._last_thrust_norm)
                    * self.controller.max_thrust_n
                    * 0.65
                )
                k_a_obs = max(
                    (t_eff_obs + q_bar_obs * self.controller.cn_alpha_s)
                    / self.controller.mass_kg,
                    15.0,
                )
                v_h = self._v_hat_obs
                alpha_perp = nose_now - float(np.dot(nose_now, v_h)) * v_h
                g_perp_obs = G_NED - float(np.dot(G_NED, v_h)) * v_h
                dv_obs = (k_a_obs * alpha_perp + g_perp_obs) / max(speed, 25.0)
                dv_obs += 0.4 * (v_gps_hat - float(np.dot(v_gps_hat, v_h)) * v_h)
                v_next = v_h + dv_obs * dt
                self._v_hat_obs = v_next / max(float(np.linalg.norm(v_next)), 1e-9)
        self.imu_buf.push(time_s, q_ned_from_copter)
        q_query_t = frame_time_s if frame_time_s is not None else (time_s - self.camera_latency_s)
        q_frame = (
            self.imu_buf.get_quat_at(q_query_t)
            if (frame_time_s is not None or self.camera_latency_s > 1e-4)
            else None
        )
        if q_frame is None:
            q_frame = q_ned_from_copter
        if self.phase != MissionPhase.VERTICAL_LAUNCH and alt_m >= 400.0:
            self.echelon_reached = True

        roi: tuple[int, int, int, int] | None = None
        cue_uv: tuple[float, float] | None = None
        tracker_out: TrackerOutput | None = None
        los_rate = 0.0
        vc_est = speed
        range_est = 9999.0

        # 1. STANDBY_RADAR: wait for launch window on best target
        if self.phase == MissionPhase.STANDBY_RADAR:
            tracks = list(self._radar_tracks.values())
            best, should_launch = select_best_target(
                launch_pos_ned=pos_ned,
                tracks=tracks,
                v_interceptor=self.cruise_speed_m_s * 0.85,
                climb_lead_s=2.0,
            )
            if best is not None:
                range_est = best.intercept_range_m
            if best is not None and should_launch:
                self.assigned_track_id = best.track_id
                self._launch_time_s = time_s
                self.phase = MissionPhase.VERTICAL_LAUNCH

            cmd = GuidanceCommand(0.0, 0.0, 0.0, 0.0, np.zeros(3))
            return MissionStepDebug(
                self.phase, self.assigned_track_id, None, None, None, 0.0, 0.0, range_est, cmd
            )

        # Retrieve propagated radar track if still pre-terminal
        assigned_tr = (
            self._radar_tracks.get(self.assigned_track_id)
            if self.assigned_track_id is not None
            else None
        )
        if assigned_tr is not None and self.phase != MissionPhase.TERMINAL_OPTICAL_PN:
            tgt_pos_est = self._propagated_track_pos(assigned_tr, time_s)
            rel_est = tgt_pos_est - pos_ned
            range_est = float(np.linalg.norm(rel_est))
            u_c, v_c, in_front = ned_dir_to_pixel(
                rel_est,
                q_frame,
                self.intr,
                firmware_mode=self.firmware_mode,
            )
            if in_front:
                cue_uv = (u_c, v_c)

        # 2. VERTICAL_LAUNCH: straight up boost for safe clearance
        if self.phase == MissionPhase.VERTICAL_LAUNCH:
            if self._launch_time_s is None:
                self._launch_time_s = time_s
            elapsed = time_s - self._launch_time_s
            cmd = self.controller.direction_to_copter_cmd(
                d_des_ned=np.array([0.0, 0.0, -1.0]),
                q_ned_from_copter=q_ned_from_copter,
                thrust_norm=0.95,
                stabilize_roll=False,
            )
            if alt_m >= self.launch_clearance_m or elapsed >= self.vertical_boost_s:
                self.phase = MissionPhase.TRANSITION_MIDCOURSE
                self.transition_done = True
            return MissionStepDebug(
                self.phase, self.assigned_track_id, None, cue_uv, None, 0.0, vc_est, range_est, cmd
            )

        # 3. TRANSITION_MIDCOURSE: pitch ~90 deg onto radar PIP lead toward echelon
        if self.phase == MissionPhase.TRANSITION_MIDCOURSE:
            if assigned_tr is not None:
                tgt_pos_est = self._propagated_track_pos(assigned_tr, time_s)
                sol = solve_intercept(
                    launch_pos_ned=pos_ned,
                    target_pos_ned=tgt_pos_est,
                    target_vel_ned=assigned_tr.vel_ned,
                    v_interceptor=max(speed, self.cruise_speed_m_s * 0.9),
                    climb_lead_s=0.0,
                    track_id=assigned_tr.track_id,
                )
                pip_dir = sol.pip_ned - pos_ned
                pn = float(np.linalg.norm(pip_dir))
                d_pip = pip_dir / max(pn, 1e-6)
                # Keep radar cue inside nose-camera FOV as we enter optical handover range
                if range_est <= self.handover_range_m + 350.0:
                    d_tgt = (tgt_pos_est - pos_ned) / max(range_est, 1e-6)
                    ang_lead = float(np.arccos(np.clip(np.dot(d_pip, d_tgt), -1.0, 1.0)))
                    max_lead = np.radians(10.0)
                    if ang_lead > max_lead:
                        w_tgt = (ang_lead - max_lead) / max(ang_lead, 1e-6)
                        d_pip = (1.0 - w_tgt) * d_pip + w_tgt * d_tgt
                        d_pip /= max(float(np.linalg.norm(d_pip)), 1e-9)
                v_des = d_pip * self.cruise_speed_m_s
                a_mid = 2.8 * (v_des - vel_ned)
                v_hat = vel_ned / max(speed, 1.0)
                g_perp = G_NED - np.dot(G_NED, v_hat) * v_hat
                a_lat = a_mid - np.dot(a_mid, v_hat) * v_hat - g_perp
                a_max = self.max_lat_accel_g * GRAVITY_M_S2
                an = float(np.linalg.norm(a_lat))
                if an > a_max:
                    a_lat *= a_max / an

                thrust_norm = self.controller.speed_hold_thrust(
                    vel_ned, alt_m, self.cruise_speed_m_s, dt, min_thrust=0.35
                )
                cmd = self.controller.accel_to_copter_cmd(
                    a_lat_cmd_ned=a_lat,
                    vel_ned=vel_ned,
                    alt_m=alt_m,
                    q_ned_from_copter=q_ned_from_copter,
                    thrust_norm=thrust_norm,
                    los_fallback_ned=d_pip,
                )

                # Handover check: switch from radar trajectory to optical detection strictly at <= handover_range_m (1 km)
                if range_est <= self.handover_range_m:
                    self.phase = MissionPhase.OPTICAL_HANDOVER
                    self.tracker.reset()
                    self.los_est.reset()
            else:
                cmd = self.controller.direction_to_copter_cmd(
                    vel_ned, q_ned_from_copter, 0.5
                )
            return MissionStepDebug(
                self.phase, self.assigned_track_id, None, cue_uv, None, 0.0, vc_est, range_est, cmd
            )

        # 4. OPTICAL_HANDOVER: radar ROI cueing + optical track confirmation
        if self.phase == MissionPhase.OPTICAL_HANDOVER:
            roi = self.tracker.predict_roi(cue_uv=cue_uv, half_size_px=70)
            dets = self.detector.detect(frame_bgr, roi=roi)
            if not dets:
                dets = self.detector.detect(frame_bgr, roi=None)
            tracker_out = self.tracker.update(
                dets, dt=dt, omega_copter=omega_copter, cue_uv=cue_uv
            )
            if tracker_out.has_track:
                los = self.los_est.update(
                    tracker_out.u,
                    tracker_out.v,
                    q_frame,
                    dt=dt,
                    measured=not tracker_out.coasting,
                    firmware_mode=self.firmware_mode,
                )
                los_rate = los.los_rate_rad_s

            # Continue midcourse PIP tracking until 3-of-5 frames locked
            if assigned_tr is not None:
                tgt_pos_est = self._propagated_track_pos(assigned_tr, time_s)
                sol = solve_intercept(
                    launch_pos_ned=pos_ned,
                    target_pos_ned=tgt_pos_est,
                    target_vel_ned=assigned_tr.vel_ned,
                    v_interceptor=max(speed, self.cruise_speed_m_s * 0.9),
                    climb_lead_s=0.0,
                    track_id=assigned_tr.track_id,
                )
                d_pip = (sol.pip_ned - pos_ned) / max(
                    float(np.linalg.norm(sol.pip_ned - pos_ned)), 1e-6
                )
                d_tgt = (tgt_pos_est - pos_ned) / max(range_est, 1e-6)
                ang_lead = float(np.arccos(np.clip(np.dot(d_pip, d_tgt), -1.0, 1.0)))
                if ang_lead > np.radians(10.0):
                    w_tgt = (ang_lead - np.radians(10.0)) / max(ang_lead, 1e-6)
                    d_pip = (1.0 - w_tgt) * d_pip + w_tgt * d_tgt
                    d_pip /= max(float(np.linalg.norm(d_pip)), 1e-9)
                v_hat = vel_ned / max(speed, 1.0)
                g_perp = G_NED - np.dot(G_NED, v_hat) * v_hat
                a_lat = 2.5 * (d_pip * self.cruise_speed_m_s - vel_ned) - g_perp
                a_lat -= np.dot(a_lat, v_hat) * v_hat
                self._target_vel_handover = assigned_tr.vel_ned.copy()
            else:
                a_lat = -G_NED
                d_pip = vel_ned / max(speed, 1.0)

            thrust_norm = self.controller.speed_hold_thrust(
                vel_ned, alt_m, self.cruise_speed_m_s, dt, min_thrust=0.30
            )
            cmd = self.controller.accel_to_copter_cmd(
                a_lat_cmd_ned=a_lat,
                vel_ned=vel_ned,
                alt_m=alt_m,
                q_ned_from_copter=q_ned_from_copter,
                thrust_norm=thrust_norm,
                los_fallback_ned=d_pip,
            )

            if tracker_out.locked:
                self.phase = MissionPhase.TERMINAL_OPTICAL_PN

            return MissionStepDebug(
                self.phase,
                self.assigned_track_id,
                roi,
                cue_uv,
                tracker_out,
                los_rate,
                vc_est,
                range_est,
                cmd,
                detections=dets,
            )

        # 5. TERMINAL_OPTICAL_PN: strictly optical + IMU, NO radar positions used!
        if self.phase == MissionPhase.TERMINAL_OPTICAL_PN:
            roi = self.tracker.predict_roi(half_size_px=75)
            dets = self.detector.detect(frame_bgr, roi=roi)
            if not dets:
                dets = self.detector.detect(frame_bgr, roi=None)

            tracker_out = self.tracker.update(
                dets, dt=dt, omega_copter=omega_copter, cue_uv=None
            )
            if tracker_out.has_track:
                los = self.los_est.update(
                    tracker_out.u,
                    tracker_out.v,
                    q_frame,
                    dt=dt,
                    measured=not tracker_out.coasting,
                    firmware_mode=self.firmware_mode,
                )
                los_rate = los.los_rate_rad_s

                if self._target_vel_handover is not None:
                    vc_est = float(
                        np.dot(vel_ned - self._target_vel_handover, los.los_ned)
                    )
                else:
                    vc_est = speed

                nose_dir = R_ned_from_nose_mode(q_ned_from_copter, self.firmware_mode)[:, 0]
                vel_use = (
                    self._v_hat_obs * speed
                    if (
                        self.firmware_mode == "arduplane_tailsitter"
                        and self._v_hat_obs is not None
                    )
                    else vel_ned
                )
                a_cmd = compute_pn_accel(
                    vel_m_ned=vel_use,
                    los_ned=los.los_ned,
                    omega_los_ned=los.omega_los_ned,
                    nav_gain=self.nav_gain,
                    vc_m_s=max(vc_est, speed * 0.7),
                    max_lat_accel_g=self.max_lat_accel_g,
                    max_off_boresight_deg=self.max_off_boresight_deg,
                    fov_bias_gain=self.fov_bias_gain,
                    nose_dir_ned=nose_dir,
                    use_nose_for_fov=(self.firmware_mode == "arduplane_tailsitter"),
                )
                thrust_norm = self.controller.speed_hold_thrust(
                    vel_ned, alt_m, self.cruise_speed_m_s, dt, min_thrust=0.35
                )
                cmd = self.controller.accel_to_copter_cmd(
                    a_lat_cmd_ned=a_cmd,
                    vel_ned=vel_use,
                    alt_m=alt_m,
                    q_ned_from_copter=q_ned_from_copter,
                    thrust_norm=thrust_norm,
                    los_fallback_ned=los.los_ned,
                )
                self._last_thrust_norm = cmd.thrust_norm
            else:
                # Track lost: hold current trajectory gently with gravity comp
                v_hat = vel_ned / max(speed, 1.0)
                g_perp = G_NED - np.dot(G_NED, v_hat) * v_hat
                thrust_norm = self.controller.speed_hold_thrust(
                    vel_ned, alt_m, self.cruise_speed_m_s, dt, min_thrust=0.35
                )
                cmd = self.controller.accel_to_copter_cmd(
                    a_lat_cmd_ned=-g_perp,
                    vel_ned=vel_ned,
                    alt_m=alt_m,
                    q_ned_from_copter=q_ned_from_copter,
                    thrust_norm=thrust_norm,
                )

            return MissionStepDebug(
                self.phase,
                self.assigned_track_id,
                roi,
                None,
                tracker_out,
                los_rate,
                vc_est,
                range_est,
                cmd,
                detections=dets,
            )

        # IMPACT / ABORT
        return MissionStepDebug(
            self.phase,
            self.assigned_track_id,
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            GuidanceCommand(0.0, 0.0, 0.0, 0.0, np.zeros(3)),
        )
