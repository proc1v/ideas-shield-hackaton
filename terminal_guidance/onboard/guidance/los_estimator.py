"""Strapdown IMU-derotated inertial Line-of-Sight (LOS) rate estimator & delay buffer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from onboard.frames import (
    CameraIntrinsics,
    FirmwareMode,
    pixel_to_ned_ray,
    quat_normalize,
    quat_slerp,
)


@dataclass(frozen=True)
class LosEstimate:
    los_ned: np.ndarray
    omega_los_ned: np.ndarray
    los_rate_rad_s: float
    valid: bool


class ImuHistoryBuffer:
    """Timestamped ring buffer of IMU quaternions for camera latency compensation."""

    def __init__(self, maxlen: int = 256) -> None:
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=maxlen)

    def clear(self) -> None:
        self._buf.clear()

    def push(self, time_s: float, q_ned_from_body: np.ndarray) -> None:
        t = float(time_s)
        q = quat_normalize(q_ned_from_body)
        if self._buf and t < self._buf[-1][0]:
            self._buf.clear()
        self._buf.append((t, q))

    def get_quat_at(self, query_time_s: float) -> np.ndarray | None:
        """Return SLERP-interpolated quaternion at query_time_s."""
        if not self._buf:
            return None
        t = float(query_time_s)
        if t <= self._buf[0][0]:
            return self._buf[0][1].copy()
        if t >= self._buf[-1][0]:
            return self._buf[-1][1].copy()

        items = list(self._buf)
        for idx in range(len(items) - 1):
            t0, q0 = items[idx]
            t1, q1 = items[idx + 1]
            if t0 <= t <= t1:
                if t1 - t0 < 1e-9:
                    return q1.copy()
                return quat_slerp(q0, q1, (t - t0) / (t1 - t0))
        return items[-1][1].copy()


class InertialLosEstimator:
    """Estimates inertial LOS unit vector and angular rate omega_los = r x r_dot in NED."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        omega_n: float = 18.0,
        zeta: float = 0.85,
        firmware_mode: FirmwareMode = "arducopter_90deg",
    ) -> None:
        self.intr = intrinsics
        self.omega_n = float(omega_n)
        self.zeta = float(zeta)
        self.firmware_mode: FirmwareMode = firmware_mode
        self.initialized = False
        self.r_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.r_dot_hat = np.zeros(3, dtype=np.float64)

    def reset(self) -> None:
        self.initialized = False
        self.r_hat = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        self.r_dot_hat = np.zeros(3, dtype=np.float64)

    def update(
        self,
        u: float,
        v: float,
        q_ned_from_mav: np.ndarray,
        dt: float,
        measured: bool = True,
        firmware_mode: FirmwareMode | None = None,
    ) -> LosEstimate:
        """Update inertial LOS filter from strapdown pixel (u, v) and IMU attitude."""
        mode = firmware_mode or self.firmware_mode
        if not self.initialized:
            if not measured:
                return LosEstimate(
                    los_ned=self.r_hat.copy(),
                    omega_los_ned=np.zeros(3),
                    los_rate_rad_s=0.0,
                    valid=False,
                )
            self.r_hat = pixel_to_ned_ray(
                u, v, self.intr, q_ned_from_mav, firmware_mode=mode
            )
            self.r_dot_hat = np.zeros(3, dtype=np.float64)
            self.initialized = True
            return LosEstimate(
                los_ned=self.r_hat.copy(),
                omega_los_ned=np.zeros(3),
                los_rate_rad_s=0.0,
                valid=True,
            )

        r_pred = self.r_hat + self.r_dot_hat * dt
        n_pred = float(np.linalg.norm(r_pred))
        if n_pred > 1e-9:
            r_pred /= n_pred

        if measured:
            r_meas = pixel_to_ned_ray(
                u, v, self.intr, q_ned_from_mav, firmware_mode=mode
            )
            err = r_meas - r_pred
            k1 = min(0.85, 2.0 * self.zeta * self.omega_n * dt)
            k2 = min(200.0, (self.omega_n * self.omega_n) * dt)
            self.r_hat = r_pred + k1 * err
            self.r_dot_hat = self.r_dot_hat + k2 * err
        else:
            self.r_hat = r_pred

        n_r = float(np.linalg.norm(self.r_hat))
        if n_r > 1e-9:
            self.r_hat /= n_r

        self.r_dot_hat = self.r_dot_hat - np.dot(self.r_dot_hat, self.r_hat) * self.r_hat
        omega_los = np.cross(self.r_hat, self.r_dot_hat)
        return LosEstimate(
            los_ned=self.r_hat.copy(),
            omega_los_ned=omega_los,
            los_rate_rad_s=float(np.linalg.norm(omega_los)),
            valid=True,
        )
