"""Gyro-aided optical target tracker with M-of-N confirmation and ROI gating."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import numpy as np

from onboard.frames import (
    CameraIntrinsics,
    FirmwareMode,
    R_CAM_FROM_NOSE,
    mav_rates_to_nose_rates,
    quat_from_axis_angle,
    quat_to_rotmat,
)
from onboard.vision.detector import Detection


@dataclass
class TrackerOutput:
    locked: bool
    has_track: bool
    coasting: bool
    u: float
    v: float
    du_px_s: float
    dv_px_s: float
    roi: tuple[int, int, int, int]
    matched_detection: Detection | None


class BaseTargetTracker(ABC):
    """Interface for replaceable optical/IR target trackers (CPU or Hailo)."""

    initialized: bool = False

    @abstractmethod
    def reset(self) -> None:
        """Reset internal tracker state before optical handover."""

    @abstractmethod
    def predict_roi(
        self,
        cue_uv: tuple[float, float] | None = None,
        half_size_px: int | None = None,
    ) -> tuple[int, int, int, int] | None:
        """Return search ROI (x0, y0, x1, y1) or None for full-frame search."""

    @abstractmethod
    def update(
        self,
        detections: list[Detection],
        dt: float,
        omega_copter: np.ndarray,
        cue_uv: tuple[float, float] | None = None,
    ) -> TrackerOutput:
        """Update tracker state from detections and return TrackerOutput."""


class OpticalTracker(BaseTargetTracker):
    """Constant-velocity pixel Kalman filter with IMU gyro rotation compensation."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        confirm_m: int = 3,
        confirm_n: int = 5,
        max_coast_frames: int = 12,
        gate_radius_px: float = 45.0,
        roi_half_size_px: int = 65,
        firmware_mode: FirmwareMode = "arducopter_90deg",
    ) -> None:
        self.intr = intrinsics
        self.confirm_m = int(confirm_m)
        self.confirm_n = int(confirm_n)
        self.max_coast_frames = int(max_coast_frames)
        self.gate_radius_px = float(gate_radius_px)
        self.roi_half_size_px = int(roi_half_size_px)
        self.firmware_mode: FirmwareMode = firmware_mode

        self.initialized = False
        self.x = np.zeros(4, dtype=np.float64)  # [u, v, du, dv]
        self.P = np.eye(4, dtype=np.float64) * 100.0
        self.hit_history: deque[bool] = deque(maxlen=self.confirm_n)
        self.missed_frames = 0
        self._confirmed = False

    def reset(self) -> None:
        self.initialized = False
        self.x = np.zeros(4, dtype=np.float64)
        self.P = np.eye(4, dtype=np.float64) * 100.0
        self.hit_history.clear()
        self.missed_frames = 0
        self._confirmed = False

    def _gyro_shift_pixel(
        self, u: float, v: float, omega_mav: np.ndarray, dt: float
    ) -> tuple[float, float]:
        """Predict stationary background pixel shift caused by own-ship rotation."""
        p_n, q_n, r_n = mav_rates_to_nose_rates(
            omega_mav[0], omega_mav[1], omega_mav[2], firmware_mode=self.firmware_mode
        )
        omega_cam = R_CAM_FROM_NOSE @ np.array([p_n, q_n, r_n], dtype=np.float64)
        ang = float(np.linalg.norm(omega_cam) * dt)
        if ang < 1e-9:
            return u, v
        ray_prev = np.array(
            [(u - self.intr.cx) / self.intr.fx, (v - self.intr.cy) / self.intr.fy, 1.0],
            dtype=np.float64,
        )
        # Body rotated by +omega_cam*dt => point in cam rotates by -omega_cam*dt
        q_rot = quat_from_axis_angle(omega_cam, -ang)
        ray_curr = quat_to_rotmat(q_rot) @ ray_prev
        if ray_curr[2] <= 1e-4:
            return u, v
        u_pred = self.intr.fx * (ray_curr[0] / ray_curr[2]) + self.intr.cx
        v_pred = self.intr.fy * (ray_curr[1] / ray_curr[2]) + self.intr.cy
        return float(u_pred), float(v_pred)

    def predict_roi(
        self,
        cue_uv: tuple[float, float] | None = None,
        half_size_px: int | None = None,
    ) -> tuple[int, int, int, int]:
        hs = int(half_size_px if half_size_px is not None else self.roi_half_size_px)
        if self.initialized:
            uc, vc = float(self.x[0]), float(self.x[1])
        elif cue_uv is not None:
            uc, vc = float(cue_uv[0]), float(cue_uv[1])
        else:
            return (0, 0, self.intr.width, self.intr.height)

        x0 = max(0, int(round(uc - hs)))
        y0 = max(0, int(round(vc - hs)))
        x1 = min(self.intr.width, int(round(uc + hs)))
        y1 = min(self.intr.height, int(round(vc + hs)))
        return (x0, y0, x1, y1)

    def update(
        self,
        detections: list[Detection],
        dt: float,
        omega_copter: np.ndarray | None = None,
        cue_uv: tuple[float, float] | None = None,
    ) -> TrackerOutput:
        omega = (
            np.asarray(omega_copter, dtype=np.float64)
            if omega_copter is not None
            else np.zeros(3, dtype=np.float64)
        )

        # Predict step
        if self.initialized:
            u_gyro, v_gyro = self._gyro_shift_pixel(self.x[0], self.x[1], omega, dt)
            F = np.array(
                [
                    [1.0, 0.0, dt, 0.0],
                    [0.0, 1.0, 0.0, dt],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            self.x[0] = u_gyro + self.x[2] * dt
            self.x[1] = v_gyro + self.x[3] * dt
            Q = np.diag([2.5, 2.5, 180.0, 180.0]) * max(dt, 1e-3)
            self.P = F @ self.P @ F.T + Q

        # Data association
        matched: Detection | None = None
        if not self.initialized:
            if detections:
                if cue_uv is not None:
                    # Pick highest-scoring detection within 65 px of radar cue
                    cands = [
                        d
                        for d in detections
                        if np.hypot(d.u - cue_uv[0], d.v - cue_uv[1]) <= 70.0
                    ]
                    if cands:
                        matched = min(
                            cands,
                            key=lambda d: np.hypot(d.u - cue_uv[0], d.v - cue_uv[1]),
                        )
                else:
                    matched = detections[0]
                if matched is not None:
                    self.initialized = True
                    self.x = np.array([matched.u, matched.v, 0.0, 0.0], dtype=np.float64)
                    self.P = np.diag([4.0, 4.0, 200.0, 200.0])
                    self.hit_history.clear()
                    self.hit_history.append(True)
                    self.missed_frames = 0
        else:
            # Gated nearest neighbor around predicted state
            gate = self.gate_radius_px + min(30.0, self.missed_frames * 5.0)
            cands = [
                d
                for d in detections
                if np.hypot(d.u - self.x[0], d.v - self.x[1]) <= gate
            ]
            if cands:
                matched = min(
                    cands,
                    key=lambda d: np.hypot(d.u - self.x[0], d.v - self.x[1])
                    - 1.5 * d.confidence,
                )
                z = np.array([matched.u, matched.v], dtype=np.float64)
                H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
                R = np.diag([1.5, 1.5])
                y_res = z - H @ self.x
                S = H @ self.P @ H.T + R
                K = self.P @ H.T @ np.linalg.inv(S)
                self.x = self.x + K @ y_res
                self.P = (np.eye(4) - K @ H) @ self.P
                self.hit_history.append(True)
                self.missed_frames = 0
            else:
                self.hit_history.append(False)
                self.missed_frames += 1
                if self.missed_frames > self.max_coast_frames:
                    self.reset()

        if self.initialized and sum(self.hit_history) >= self.confirm_m:
            self._confirmed = True
        locked = self.initialized and self._confirmed
        roi = self.predict_roi(cue_uv=cue_uv)
        return TrackerOutput(
            locked=bool(locked),
            has_track=self.initialized,
            coasting=bool(self.initialized and matched is None),
            u=float(self.x[0]) if self.initialized else -1.0,
            v=float(self.x[1]) if self.initialized else -1.0,
            du_px_s=float(self.x[2]) if self.initialized else 0.0,
            dv_px_s=float(self.x[3]) if self.initialized else 0.0,
            roi=roi,
            matched_detection=matched,
        )
