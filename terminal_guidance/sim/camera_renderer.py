"""Standard-graphics 60 FPS nose camera renderer (640x512, InfiRay 9.1mm geometry)."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from onboard.frames import CameraIntrinsics, R_ned_from_cam
from sim.target_sim import TargetSimulator, TargetState


@dataclass
class TargetRenderTruth:
    target_id: int
    in_frame: bool
    range_m: float
    u: float
    v: float
    w_px: float
    h_px: float


@dataclass
class RenderOutput:
    frame_bgr: np.ndarray
    truths: list[TargetRenderTruth]


class NoseCameraRenderer:
    """Fast 60 FPS BGR renderer for nose-mounted 640x512 camera."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        enable_clouds: bool = True,
        noise_std: float = 2.0,
        seed: int = 77,
    ) -> None:
        self.intr = intrinsics
        self.enable_clouds = enable_clouds
        self.noise_std = float(noise_std)
        self.rng = np.random.default_rng(seed)

        # Precompute normalized pixel grid at half resolution for ultra-fast sky/ground
        hw, hh = intrinsics.width // 2, intrinsics.height // 2
        xs = (np.arange(hw, dtype=np.float32) * 2.0 + 0.5 - intrinsics.cx) / intrinsics.fx
        ys = (np.arange(hh, dtype=np.float32) * 2.0 + 0.5 - intrinsics.cy) / intrinsics.fy
        self._grid_x, self._grid_y = np.meshgrid(xs, ys)
        self._hw = hw
        self._hh = hh

        # Fixed 3D cloud distractors in NED (far horizon & upper sky)
        self._clouds_ned = [
            (np.array([4500.0, -1800.0, -1600.0]), 260.0),
            (np.array([5200.0, 2100.0, -1900.0]), 320.0),
            (np.array([-3800.0, 2800.0, -1700.0]), 280.0),
            (np.array([3200.0, 4200.0, -1450.0]), 240.0),
            (np.array([4000.0, 400.0, -2200.0]), 350.0),
            (np.array([-4200.0, -2400.0, -1800.0]), 300.0),
        ]

    def _render_sky_ground(self, R_ned_cam: np.ndarray) -> np.ndarray:
        """Render analytical sky gradient and textured ground plane from attitude."""
        row2 = R_ned_cam[2, :]  # Down component of camera ray
        # Unnormalized ray Down component: row2[0]*x + row2[1]*y + row2[2]
        dz = row2[0] * self._grid_x + row2[1] * self._grid_y + row2[2]
        norm = np.sqrt(self._grid_x * self._grid_x + self._grid_y * self._grid_y + 1.0)
        sin_down = np.clip(dz / norm, -1.0, 1.0)

        half_bgr = np.empty((self._hh, self._hw, 3), dtype=np.float32)
        sky_mask = sin_down <= 0.0
        elev = np.clip(-sin_down, 0.0, 1.0)  # 0 at horizon, 1 at zenith
        depr = np.clip(sin_down, 0.0, 1.0)   # 0 at horizon, 1 straight down

        # Sky: horizon (225, 212, 198) -> zenith (158, 118, 86) in BGR
        sky_b = 225.0 - 67.0 * np.power(elev, 0.55)
        sky_g = 212.0 - 94.0 * np.power(elev, 0.65)
        sky_r = 198.0 - 112.0 * np.power(elev, 0.70)

        # Ground: hazy horizon (190, 194, 188) -> earthy green-brown (72, 108, 92)
        gnd_b = 190.0 - 118.0 * np.power(depr, 0.45)
        gnd_g = 194.0 - 86.0 * np.power(depr, 0.45)
        gnd_r = 188.0 - 96.0 * np.power(depr, 0.45)

        half_bgr[..., 0] = np.where(sky_mask, sky_b, gnd_b)
        half_bgr[..., 1] = np.where(sky_mask, sky_g, gnd_g)
        half_bgr[..., 2] = np.where(sky_mask, sky_r, gnd_r)

        frame = cv2.resize(
            half_bgr, (self.intr.width, self.intr.height), interpolation=cv2.INTER_LINEAR
        )
        return frame

    def _draw_clouds(
        self, frame: np.ndarray, pos_ned: np.ndarray, R_cam_ned: np.ndarray
    ) -> None:
        if not self.enable_clouds:
            return
        for c_ned, radius_m in self._clouds_ned:
            rel = c_ned - pos_ned
            v_cam = R_cam_ned @ rel
            if v_cam[2] <= 50.0:
                continue
            u = int(round(self.intr.fx * (v_cam[0] / v_cam[2]) + self.intr.cx))
            v = int(round(self.intr.fy * (v_cam[1] / v_cam[2]) + self.intr.cy))
            rx_px = int(max(6, self.intr.fx * radius_m / v_cam[2]))
            ry_px = int(max(4, rx_px * 0.42))
            x0 = max(0, u - rx_px - 2)
            x1 = min(self.intr.width, u + rx_px + 3)
            y0 = max(0, v - ry_px - 2)
            y1 = min(self.intr.height, v + ry_px + 3)
            if x1 > x0 and y1 > y0:
                roi = frame[y0:y1, x0:x1]
                overlay = roi.copy()
                cv2.ellipse(
                    overlay,
                    (u - x0, v - y0),
                    (rx_px, ry_px),
                    0,
                    0,
                    360,
                    (232.0, 228.0, 224.0),
                    -1,
                    lineType=cv2.LINE_AA,
                )
                cv2.addWeighted(overlay, 0.35, roi, 0.65, 0.0, dst=roi)

    def _draw_target(
        self,
        frame: np.ndarray,
        target: TargetState,
        mesh_parts: list[tuple[np.ndarray, tuple[int, int, int]]],
        cam_pos_ned: np.ndarray,
        R_cam_ned: np.ndarray,
    ) -> TargetRenderTruth:
        rel_ned = target.pos_ned - cam_pos_ned
        dist_m = float(np.linalg.norm(rel_ned))
        v_cam_center = R_cam_ned @ rel_ned
        if v_cam_center[2] <= 0.5:
            return TargetRenderTruth(target.target_id, False, dist_m, 0.0, 0.0, 0.0, 0.0)

        u_c = float(self.intr.fx * (v_cam_center[0] / v_cam_center[2]) + self.intr.cx)
        v_c = float(self.intr.fy * (v_cam_center[1] / v_cam_center[2]) + self.intr.cy)
        in_bounds = (
            0.0 <= u_c < self.intr.width and 0.0 <= v_c < self.intr.height
        )

        # Project 3D mesh vertices
        R_ned_body = target.body_to_ned_matrix()
        all_pts: list[np.ndarray] = []
        poly_list: list[tuple[np.ndarray, tuple[int, int, int]]] = []
        for verts_local, base_bgr in mesh_parts:
            verts_ned = (R_ned_body @ verts_local.T).T + target.pos_ned
            verts_cam = (R_cam_ned @ (verts_ned - cam_pos_ned).T).T
            z = np.maximum(verts_cam[:, 2], 0.2)
            us = self.intr.fx * (verts_cam[:, 0] / z) + self.intr.cx
            vs = self.intr.fy * (verts_cam[:, 1] / z) + self.intr.cy
            pts = np.stack([us, vs], axis=-1)
            all_pts.append(pts)
            poly_list.append((pts, base_bgr))

        stacked = np.vstack(all_pts)
        u_min, v_min = float(np.min(stacked[:, 0])), float(np.min(stacked[:, 1]))
        u_max, v_max = float(np.max(stacked[:, 0])), float(np.max(stacked[:, 1]))
        w_px = max(0.5, u_max - u_min)
        h_px = max(0.5, v_max - v_min)
        span_px = max(w_px, h_px)

        if not (
            u_max >= -10.0
            and u_min < self.intr.width + 10.0
            and v_max >= -10.0
            and v_min < self.intr.height + 10.0
        ):
            return TargetRenderTruth(target.target_id, False, dist_m, u_c, v_c, w_px, h_px)

        # Atmospheric contrast attenuation with range
        haze = float(np.exp(-dist_m / 2800.0))

        if span_px >= 3.5:
            for pts, base_bgr in poly_list:
                pts_int = np.round(pts).astype(np.int32)
                # Blend target dark silhouette with sky/haze
                col = tuple(
                    float(c * haze + 185.0 * (1.0 - haze)) for c in base_bgr
                )
                cv2.fillPoly(frame, [pts_int], col, lineType=cv2.LINE_AA)

        # Sub-pixel anti-aliased energy spot for long-range 400-1000 m visibility
        if span_px < 6.0:
            patch_r = 4
            ui, vi = int(round(u_c)), int(round(v_c))
            x0 = max(0, ui - patch_r)
            x1 = min(self.intr.width, ui + patch_r + 1)
            y0 = max(0, vi - patch_r)
            y1 = min(self.intr.height, vi + patch_r + 1)
            if x1 > x0 and y1 > y0:
                xs = np.arange(x0, x1, dtype=np.float32)[None, :]
                ys = np.arange(y0, y1, dtype=np.float32)[:, None]
                sigma = max(0.75, 0.32 * span_px)
                dist2 = (xs - u_c) ** 2 + (ys - v_c) ** 2
                weight = np.exp(-0.5 * dist2 / (sigma * sigma))
                # Physical fill factor so 1.5-3 px target retains visible contrast
                fill = min(1.0, max(0.32, (span_px / 2.2) ** 1.3)) * haze
                alpha = np.clip(weight * fill, 0.0, 0.92)[..., None]
                dark_target = np.array([34.0, 38.0, 44.0], dtype=np.float32)
                patch = frame[y0:y1, x0:x1]
                frame[y0:y1, x0:x1] = patch * (1.0 - alpha) + dark_target * alpha

        return TargetRenderTruth(
            target_id=target.target_id,
            in_frame=in_bounds,
            range_m=dist_m,
            u=u_c,
            v=v_c,
            w_px=w_px,
            h_px=h_px,
        )

    def render(
        self,
        cam_pos_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        target_sim: TargetSimulator,
    ) -> RenderOutput:
        R_ned_cam = R_ned_from_cam(q_ned_from_copter)
        R_cam_ned = R_ned_cam.T

        frame = self._render_sky_ground(R_ned_cam)
        self._draw_clouds(frame, cam_pos_ned, R_cam_ned)

        # Render farthest targets first (painter's algorithm)
        targets_sorted = sorted(
            target_sim.all_targets(),
            key=lambda t: float(np.linalg.norm(t.pos_ned - cam_pos_ned)),
            reverse=True,
        )
        truths: list[TargetRenderTruth] = []
        for t in targets_sorted:
            truth = self._draw_target(
                frame, t, target_sim.mesh_parts, cam_pos_ned, R_cam_ned
            )
            truths.append(truth)

        if self.noise_std > 0.0:
            noise = self.rng.normal(0.0, self.noise_std, size=frame.shape).astype(
                np.float32
            )
            frame += noise

        frame_u8 = np.clip(frame, 0.0, 255.0).astype(np.uint8)
        return RenderOutput(frame_bgr=frame_u8, truths=truths)


def render_hud(frame_bgr: np.ndarray, hud: dict) -> np.ndarray:
    """Overlay clean telemetry, ROI, optical lock, and axis-swap diagnostics on frame."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Center boresight reticle
    cx, cy = w // 2, h // 2
    cv2.line(vis, (cx - 12, cy), (cx - 4, cy), (190, 220, 190), 1, cv2.LINE_AA)
    cv2.line(vis, (cx + 4, cy), (cx + 12, cy), (190, 220, 190), 1, cv2.LINE_AA)
    cv2.line(vis, (cx, cy - 12), (cx, cy - 4), (190, 220, 190), 1, cv2.LINE_AA)
    cv2.line(vis, (cx, cy + 4), (cx, cy + 12), (190, 220, 190), 1, cv2.LINE_AA)

    # Radar cue crosshair (shown during radar trajectory & optical handover before lock)
    cue_uv = hud.get("cue_uv")
    locked = bool(hud.get("optical_locked", False))
    if cue_uv is not None and not locked:
        cu, cv_y = int(round(cue_uv[0])), int(round(cue_uv[1]))
        if 0 <= cu < w and 0 <= cv_y < h:
            cv2.circle(vis, (cu, cv_y), 12, (0, 145, 255), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                "RADAR",
                (min(w - 50, cu + 14), max(56, cv_y + 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 145, 255),
                1,
                cv2.LINE_AA,
            )

    # Radar/Tracker ROI box
    roi = hud.get("roi")
    if roi is not None:
        x0, y0, x1, y1 = [int(v) for v in roi]
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 210, 255), 1, cv2.LINE_AA)

    # Raw detector bounding boxes (cyan)
    detections = hud.get("detections") or []
    for det in detections[:5]:
        bx0, by0, bx1, by1 = [int(v) for v in det.bbox]
        cv2.rectangle(vis, (bx0 - 2, by0 - 2), (bx1 + 2, by1 + 2), (255, 220, 0), 1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"DET {det.snr:.1f}",
            (max(2, bx0 - 2), max(55, by0 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.35,
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    # Optical tracker lock crosshair
    track_uv = hud.get("track_uv")
    if track_uv is not None:
        tu, tv = int(round(track_uv[0])), int(round(track_uv[1]))
        col = (0, 255, 90) if locked else (0, 180, 255)
        cv2.rectangle(vis, (tu - 14, tv - 14), (tu + 14, tv + 14), col, 2, cv2.LINE_AA)
        cv2.circle(vis, (tu, tv), 2, col, -1)

    # Top telemetry strip
    phase = str(hud.get("phase", ""))
    spd_kmh = hud.get("speed_kmh", 0.0)
    alt_m = hud.get("alt_m", 0.0)
    rng_m = hud.get("range_m", 0.0)
    vc = hud.get("vc_m_s", 0.0)
    t_s = hud.get("time_s", 0.0)
    g_load = hud.get("g_load", 1.0)
    handover_km = float(hud.get("handover_range_m", 1000.0)) / 1000.0

    cv2.rectangle(vis, (0, 0), (w, 42), (18, 22, 26), -1)
    cv2.putText(
        vis,
        f"PHASE: {phase}   T+{t_s:05.2f}s   RNG: {rng_m:6.1f}m   Vc: {vc:5.1f}m/s",
        (10, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (235, 245, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"SPD: {spd_kmh:5.1f} km/h   ALT: {alt_m:5.1f} m   LOAD: {g_load:4.1f} g",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (140, 235, 180),
        1,
        cv2.LINE_AA,
    )

    # Top-right guidance mode badge (Radar Trajectory -> Detection <= 1 km -> Tracker Locked)
    if "TERMINAL_OPTICAL_PN" in phase:
        badge_txt, badge_col = "TRACKER LOCKED (OPTICAL)", (0, 235, 90)
    elif "OPTICAL_HANDOVER" in phase:
        badge_txt, badge_col = f"DETECTION ACTIVE (<={handover_km:.1f}km)", (0, 220, 255)
    elif hud.get("radar_mode") == "spherical_ekf":
        badge_txt, badge_col = "RADAR EKF TRAJECTORY", (0, 150, 255)
    else:
        badge_txt, badge_col = "RADAR TRAJECTORY", (0, 150, 255)
    cv2.putText(
        vis,
        badge_txt,
        (w - 205, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        badge_col,
        1,
        cv2.LINE_AA,
    )

    # Bottom axis-swap telemetry (ArduCopter rates)
    rates = hud.get("copter_rates", (0.0, 0.0, 0.0))
    thr = hud.get("thrust_norm", 0.0)
    los_deg_s = hud.get("los_rate_deg_s", 0.0)
    cv2.rectangle(vis, (0, h - 24), (w, h), (18, 22, 26), -1)
    cv2.putText(
        vis,
        (
            f"COPTER CMD R(yaw):{rates[0]:+5.2f} P:{rates[1]:+5.2f} "
            f"Y(-roll):{rates[2]:+5.2f} rad/s  THR:{thr*100:4.0f}%  LOS:{los_deg_s:4.1f}d/s"
        ),
        (8, h - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        (200, 220, 240),
        1,
        cv2.LINE_AA,
    )
    return vis
