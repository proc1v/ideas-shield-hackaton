"""ENU spherical radar + 6-state EKF/Converted KF + ENU<->NED bridge.

Reimplementation of the drone_simulation/ tactical spherical radar &
Kalman-filter tracker with a live ``poll()`` API and an NED boundary for
the 6-DoF tailsitter pipeline. Fidelity to the original is pinned by the
cross-stack conformance tests at the repository root (same measurement
stream => identical state estimates).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

from sim.radar_sim import RadarTrack
from sim.target_sim import TargetSimulator


def enu_to_ned(v: np.ndarray) -> np.ndarray:
    """Convert a 3-vector from ENU [E, N, U] to NED [N, E, D] (self-inverse)."""
    arr = np.asarray(v, dtype=np.float64)
    return np.array([arr[1], arr[0], -arr[2]], dtype=np.float64)


def ned_to_enu(v: np.ndarray) -> np.ndarray:
    """Convert a 3-vector from NED [N, E, D] to ENU [E, N, U] (self-inverse)."""
    arr = np.asarray(v, dtype=np.float64)
    return np.array([arr[1], arr[0], -arr[2]], dtype=np.float64)


def wrap_angle_rad_pi(angle: float) -> float:
    """Wrap angle in radians into [-pi, pi)."""
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def cartesian_to_radar(
    pos_enu: np.ndarray,
    vel_enu: np.ndarray,
    radar_pos_enu: np.ndarray | None = None,
) -> tuple[float, float, float, float]:
    """Convert ENU Cartesian position/velocity to spherical (r_m, az_deg, el_deg, r_dot_mps).

    Azimuth is clockwise from North (+Y) toward East (+X) in [0, 360) deg.
    Elevation is above the horizontal plane in [-90, 90] deg.
    """
    origin = (
        np.zeros(3, dtype=np.float64)
        if radar_pos_enu is None
        else np.asarray(radar_pos_enu, dtype=np.float64)
    )
    dp = np.asarray(pos_enu, dtype=np.float64) - origin
    vel = np.asarray(vel_enu, dtype=np.float64)
    dx, dy, dz = float(dp[0]), float(dp[1]), float(dp[2])
    rho = float(np.hypot(dx, dy))
    r = float(np.sqrt(dx * dx + dy * dy + dz * dz))
    az_deg = float(np.degrees(np.arctan2(dx, dy)) % 360.0)
    el_deg = float(np.degrees(np.arctan2(dz, rho)))
    r_dot = float(np.dot(dp, vel) / max(r, 1e-9))
    return r, az_deg, el_deg, r_dot


def radar_to_cartesian(
    r_m: float,
    az_deg: float,
    el_deg: float,
    radar_pos_enu: np.ndarray | None = None,
) -> np.ndarray:
    """Convert spherical radar (r_m, az_deg, el_deg) to ENU Cartesian position."""
    origin = (
        np.zeros(3, dtype=np.float64)
        if radar_pos_enu is None
        else np.asarray(radar_pos_enu, dtype=np.float64)
    )
    az = float(np.radians(az_deg))
    el = float(np.radians(el_deg))
    c_el = float(np.cos(el))
    dp = np.array(
        [
            r_m * c_el * np.sin(az),
            r_m * c_el * np.cos(az),
            r_m * np.sin(el),
        ],
        dtype=np.float64,
    )
    return origin + dp


def spherical_to_enu_jacobian(r_m: float, az_rad: float, el_rad: float) -> np.ndarray:
    """3x3 Jacobian d(x, y, z) / d(r, az_rad, el_rad) in ENU."""
    s_az, c_az = float(np.sin(az_rad)), float(np.cos(az_rad))
    s_el, c_el = float(np.sin(el_rad)), float(np.cos(el_rad))
    return np.array(
        [
            [c_el * s_az, r_m * c_el * c_az, -r_m * s_el * s_az],
            [c_el * c_az, -r_m * c_el * s_az, -r_m * s_el * c_az],
            [s_el, 0.0, r_m * c_el],
        ],
        dtype=np.float64,
    )


def radar_measurement_function(
    state_enu: np.ndarray,
    radar_pos_enu: np.ndarray | None = None,
) -> np.ndarray:
    """Predicted 4D measurement [r, az_rad, el_rad, r_dot] from 6-state [x, y, z, vx, vy, vz]."""
    origin = (
        np.zeros(3, dtype=np.float64)
        if radar_pos_enu is None
        else np.asarray(radar_pos_enu, dtype=np.float64)
    )
    dp = state_enu[:3] - origin
    vel = state_enu[3:]
    dx, dy, dz = float(dp[0]), float(dp[1]), float(dp[2])
    rho = float(np.hypot(dx, dy))
    r = float(np.sqrt(dx * dx + dy * dy + dz * dz))
    r_safe = max(r, 1e-9)
    az_rad = float(np.arctan2(dx, dy))
    el_rad = float(np.arctan2(dz, rho))
    r_dot = float(np.dot(dp, vel) / r_safe)
    return np.array([r, az_rad, el_rad, r_dot], dtype=np.float64)


def radar_measurement_jacobian(
    state_enu: np.ndarray,
    radar_pos_enu: np.ndarray | None = None,
) -> np.ndarray:
    """Analytic 4x6 Jacobian H = d[r, az_rad, el_rad, r_dot] / d[x, y, z, vx, vy, vz]."""
    origin = (
        np.zeros(3, dtype=np.float64)
        if radar_pos_enu is None
        else np.asarray(radar_pos_enu, dtype=np.float64)
    )
    dp = state_enu[:3] - origin
    vel = state_enu[3:]
    dx, dy, dz = float(dp[0]), float(dp[1]), float(dp[2])
    r = max(float(np.sqrt(dx * dx + dy * dy + dz * dz)), 1e-6)
    rho = max(float(np.hypot(dx, dy)), 1e-6)
    r2 = r * r
    rho2 = rho * rho
    r_dot = float(np.dot(dp, vel) / r)

    H = np.zeros((4, 6), dtype=np.float64)
    H[0, :3] = dp / r
    H[1, 0] = dy / rho2
    H[1, 1] = -dx / rho2
    H[2, 0] = -(dx * dz) / (r2 * rho)
    H[2, 1] = -(dy * dz) / (r2 * rho)
    H[2, 2] = rho / r2
    H[3, :3] = (vel - r_dot * (dp / r)) / r
    H[3, 3:] = dp / r
    return H


@dataclass(frozen=True)
class SphericalRadarConfig:
    """Spherical radar & EKF parameters.

    Defaults are aligned with ``drone_simulation/config.py`` (RadarConfig
    and KalmanConfig); scenario YAMLs may override per scenario.
    """

    radar_pos_ned: tuple[float, float, float] = (0.0, 0.0, 0.0)
    max_range_m: float = 10_000.0
    update_hz: float = 2.0
    detection_probability: float = 0.9
    sigma_range_m: float = 5.0
    sigma_az_deg: float = 0.3
    sigma_el_deg: float = 0.3
    sigma_rdot_mps: float = 0.5
    bias_range_m: float = 0.0
    bias_az_deg: float = 0.0
    bias_el_deg: float = 0.0
    bias_rdot_mps: float = 0.0
    ekf_mode: Literal["ekf", "converted"] = "ekf"
    process_noise_psd: float = 0.05
    initial_velocity_std_mps: float = 50.0
    min_updates_to_emit: int = 2


@dataclass(frozen=True)
class SphericalMeasurement:
    timestamp_s: float
    r_m: float
    az_deg: float
    el_deg: float
    r_dot_mps: float


class SphericalKalmanFilter:
    """6-state ENU constant-velocity EKF / Converted-Measurement KF."""

    def __init__(self, config: SphericalRadarConfig) -> None:
        self.cfg = config
        self.radar_pos_enu = ned_to_enu(np.asarray(config.radar_pos_ned, dtype=np.float64))
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.initialized = False
        self.updates = 0

    def _spherical_pos_cov(self, r_m: float, az_deg: float, el_deg: float) -> np.ndarray:
        """ENU position covariance from spherical noise (matches drone_simulation)."""
        J = spherical_to_enu_jacobian(r_m, float(np.radians(az_deg)), float(np.radians(el_deg)))
        sigma_sph = np.diag(
            [
                self.cfg.sigma_range_m ** 2,
                float(np.radians(self.cfg.sigma_az_deg)) ** 2,
                float(np.radians(self.cfg.sigma_el_deg)) ** 2,
            ]
        )
        return J @ sigma_sph @ J.T

    def initialize(self, meas: SphericalMeasurement) -> None:
        pos_enu = radar_to_cartesian(
            meas.r_m, meas.az_deg, meas.el_deg, self.radar_pos_enu
        )
        self.x = np.zeros(6, dtype=np.float64)
        self.x[:3] = pos_enu
        # Velocity starts at the measured radial velocity along the line of
        # sight (tangential component unknown -> zero), matching
        # drone_simulation's RadarTracker.initialise: the very next gated
        # update already sees a sane rdot prediction.
        los = pos_enu - self.radar_pos_enu
        los_hat = los / max(float(np.linalg.norm(los)), 1e-9)
        self.x[3:] = float(meas.r_dot_mps) * los_hat
        self.P = np.zeros((6, 6), dtype=np.float64)
        self.P[:3, :3] = self._spherical_pos_cov(meas.r_m, meas.az_deg, meas.el_deg) + (
            1e-6 * np.eye(3, dtype=np.float64)
        )
        self.P[3:, 3:] = (self.cfg.initial_velocity_std_mps ** 2) * np.eye(3, dtype=np.float64)
        self.initialized = True
        self.updates = 1

    def predict(self, dt: float) -> None:
        if not self.initialized or dt <= 0.0:
            return
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        dt2 = dt * dt
        dt3 = dt2 * dt
        q_block = self.cfg.process_noise_psd * np.array(
            [[dt3 / 3.0, dt2 / 2.0], [dt2 / 2.0, dt]], dtype=np.float64
        )
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            idx = [i, i + 3]
            Q[np.ix_(idx, idx)] = q_block

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def update(self, meas: SphericalMeasurement) -> None:
        if not self.initialized:
            self.initialize(meas)
            return

        eye6 = np.eye(6, dtype=np.float64)
        if self.cfg.ekf_mode == "converted":
            z_pos = radar_to_cartesian(
                meas.r_m, meas.az_deg, meas.el_deg, self.radar_pos_enu
            )
            R_pos = self._spherical_pos_cov(meas.r_m, meas.az_deg, meas.el_deg)
            H_pos = np.zeros((3, 6), dtype=np.float64)
            H_pos[:, :3] = np.eye(3, dtype=np.float64)
            y = z_pos - H_pos @ self.x
            S = H_pos @ self.P @ H_pos.T + R_pos
            K = np.linalg.solve(S, H_pos @ self.P).T
            self.x = self.x + K @ y
            I_KH = eye6 - K @ H_pos
            self.P = I_KH @ self.P @ I_KH.T + K @ R_pos @ K.T
        else:
            z = np.array(
                [
                    meas.r_m,
                    float(np.radians(meas.az_deg)),
                    float(np.radians(meas.el_deg)),
                    meas.r_dot_mps,
                ],
                dtype=np.float64,
            )
            h_x = radar_measurement_function(self.x, self.radar_pos_enu)
            H = radar_measurement_jacobian(self.x, self.radar_pos_enu)
            y = z - h_x
            y[1] = wrap_angle_rad_pi(float(y[1]))
            R = np.diag(
                [
                    self.cfg.sigma_range_m ** 2,
                    float(np.radians(self.cfg.sigma_az_deg)) ** 2,
                    float(np.radians(self.cfg.sigma_el_deg)) ** 2,
                    self.cfg.sigma_rdot_mps ** 2,
                ]
            )
            S = H @ self.P @ H.T + R
            K = np.linalg.solve(S, H @ self.P).T
            self.x = self.x + K @ y
            I_KH = eye6 - K @ H
            self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        self.P = 0.5 * (self.P + self.P.T)
        self.updates += 1

    @property
    def pos_enu(self) -> np.ndarray:
        return self.x[:3].copy()

    @property
    def vel_enu(self) -> np.ndarray:
        return self.x[3:].copy()


class SphericalRadarEKFSimulator:
    """Multi-target spherical radar + per-target ENU EKF outputting NED RadarTrack objects."""

    def __init__(self, config: SphericalRadarConfig | None = None, seed: int = 123) -> None:
        self.config = config or SphericalRadarConfig()
        self.radar_pos_enu = ned_to_enu(np.asarray(self.config.radar_pos_ned, dtype=np.float64))
        self.period_s = 1.0 / max(0.5, float(self.config.update_hz))
        self.rng = np.random.default_rng(seed)
        self._last_scan_s = -1e9
        self._filters: dict[int, SphericalKalmanFilter] = {}
        self._cached_tracks: list[RadarTrack] = []

    def reset(self) -> None:
        self._last_scan_s = -1e9
        self._filters = {}
        self._cached_tracks = []

    def poll(self, time_s: float, target_sim: TargetSimulator) -> tuple[list[RadarTrack], bool]:
        """Return (tracks_ned, is_fresh_scan) at simulation time_s."""
        if time_s - self._last_scan_s + 1e-9 < self.period_s:
            return self._cached_tracks, False

        dt_scan = (time_s - self._last_scan_s) if self._last_scan_s > -1e8 else self.period_s
        self._last_scan_s = time_s

        tracks: list[RadarTrack] = []
        for t in target_sim.all_targets():
            kf = self._filters.get(t.target_id)
            if kf is not None and kf.initialized:
                kf.predict(dt_scan)

            pos_enu = ned_to_enu(t.pos_ned)
            vel_enu = ned_to_enu(t.vel_ned)
            r_true, az_true, el_true, rdot_true = cartesian_to_radar(
                pos_enu, vel_enu, self.radar_pos_enu
            )

            detected = (
                r_true <= self.config.max_range_m
                and float(self.rng.random()) <= self.config.detection_probability
            )
            if detected:
                meas = SphericalMeasurement(
                    timestamp_s=time_s,
                    r_m=max(
                        1.0,
                        r_true
                        + self.config.bias_range_m
                        + float(self.rng.normal(0.0, self.config.sigma_range_m)),
                    ),
                    az_deg=(
                        az_true
                        + self.config.bias_az_deg
                        + float(self.rng.normal(0.0, self.config.sigma_az_deg))
                    )
                    % 360.0,
                    el_deg=float(
                        np.clip(
                            el_true
                            + self.config.bias_el_deg
                            + float(self.rng.normal(0.0, self.config.sigma_el_deg)),
                            -89.9,
                            89.9,
                        )
                    ),
                    r_dot_mps=rdot_true
                    + self.config.bias_rdot_mps
                    + float(self.rng.normal(0.0, self.config.sigma_rdot_mps)),
                )
                if kf is None:
                    kf = SphericalKalmanFilter(self.config)
                    kf.initialize(meas)
                    self._filters[t.target_id] = kf
                else:
                    kf.update(meas)

            if (
                kf is not None
                and kf.initialized
                and kf.updates >= self.config.min_updates_to_emit
            ):
                tracks.append(
                    RadarTrack(
                        track_id=t.target_id,
                        timestamp_s=time_s,
                        pos_ned=enu_to_ned(kf.pos_enu),
                        vel_ned=enu_to_ned(kf.vel_enu),
                    )
                )

        self._cached_tracks = tracks
        return tracks, True


def build_spherical_radar_from_cfg(
    radar_cfg: dict | None = None,
    ekf_mode_override: str | None = None,
    seed: int = 123,
) -> SphericalRadarEKFSimulator:
    """Build a SphericalRadarEKFSimulator from a scenario radar config dict."""
    rc = radar_cfg or {}
    ekf_mode = ekf_mode_override if ekf_mode_override is not None else rc.get("ekf_mode", "ekf")
    radar_pos = tuple(float(x) for x in rc.get("radar_pos_ned", (0.0, 0.0, 0.0)))
    cfg = SphericalRadarConfig(
        radar_pos_ned=(radar_pos[0], radar_pos[1], radar_pos[2]),
        max_range_m=float(rc.get("max_range_m", 10_000.0)),
        update_hz=float(rc.get("update_hz", 2.0)),
        detection_probability=float(rc.get("detection_probability", 0.9)),
        sigma_range_m=float(rc.get("sigma_range_m", 5.0)),
        sigma_az_deg=float(rc.get("sigma_az_deg", 0.3)),
        sigma_el_deg=float(rc.get("sigma_el_deg", 0.3)),
        sigma_rdot_mps=float(rc.get("sigma_rdot_mps", 0.5)),
        bias_range_m=float(rc.get("bias_range_m", 0.0)),
        bias_az_deg=float(rc.get("bias_az_deg", 0.0)),
        bias_el_deg=float(rc.get("bias_el_deg", 0.0)),
        bias_rdot_mps=float(rc.get("bias_rdot_mps", 0.0)),
        ekf_mode="converted" if ekf_mode == "converted" else "ekf",
        process_noise_psd=float(rc.get("process_noise_psd", 0.05)),
        initial_velocity_std_mps=float(rc.get("initial_velocity_std_mps", 50.0)),
        min_updates_to_emit=int(rc.get("min_updates_to_emit", 2)),
    )
    return SphericalRadarEKFSimulator(config=cfg, seed=seed)
