"""Quaternion coordinate frame transforms and tailsitter axis swaps.

Conventions:
- Quaternions are scalar-first ``[w, x, y, z]`` representing passive/active
  frame rotation ``R_ned_from_body`` such that ``v_ned = R @ v_body``,
  matching MAVLink ``ATTITUDE_QUATERNION``.
- NED (World): +X North, +Y East, +Z Down.
- Copter FRD (c): +X_c front, +Y_c right, +Z_c down (nose & thrust along -Z_c).
- Nose FRD (n): +X_n forward (-Z_c), +Y_n right (+Y_c), +Z_n down (+X_c).
- Camera RDF (cam): +X_cam right (+Y_n), +Y_cam down (+Z_n), +Z_cam forward (+X_n).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

FirmwareMode = Literal["arducopter_90deg", "arduplane_tailsitter"]


# Exact fixed orthogonal rotations (all det == +1)
R_NOSE_FROM_COPTER = np.array(
    [
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
R_COPTER_FROM_NOSE = R_NOSE_FROM_COPTER.T

R_CAM_FROM_NOSE = np.array(
    [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
R_NOSE_FROM_CAM = R_CAM_FROM_NOSE.T


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics for InfiRay 640 Mini (9.1 mm)."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @classmethod
    def from_dict(cls, cfg: dict) -> "CameraIntrinsics":
        return cls(
            width=int(cfg["width"]),
            height=int(cfg["height"]),
            fx=float(cfg["fx"]),
            fy=float(cfg["fy"]),
            cx=float(cfg["cx"]),
            cy=float(cfg["cy"]),
        )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    """Return unit quaternion with non-negative scalar part if desired (normalizes only)."""
    q = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Conjugate (inverse for unit quaternion) of [w, x, y, z]."""
    q = np.asarray(q, dtype=np.float64)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of two scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [w, x, y, z] to 3x3 rotation matrix R_ned_from_body."""
    w, x, y, z = quat_normalize(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 proper orthogonal matrix to scalar-first quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=np.float64)
    tr = np.trace(R)
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return quat_normalize(np.array([w, x, y, z], dtype=np.float64))


def quat_from_axis_angle(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    """Create unit quaternion for rotation around unit axis by angle_rad."""
    axis = np.asarray(axis, dtype=np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle_rad) < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = axis / n
    half = 0.5 * angle_rad
    s = np.sin(half)
    return quat_normalize(np.array([np.cos(half), u[0] * s, u[1] * s, u[2] * s]))


def quat_integrate_body_rates(
    q_ned_from_body: np.ndarray, omega_body: np.ndarray, dt: float
) -> np.ndarray:
    """Exact exponential-map integration of body angular velocity over dt."""
    omega = np.asarray(omega_body, dtype=np.float64)
    theta = np.linalg.norm(omega) * dt
    if theta < 1e-12:
        dq = np.array(
            [1.0, 0.5 * omega[0] * dt, 0.5 * omega[1] * dt, 0.5 * omega[2] * dt],
            dtype=np.float64,
        )
    else:
        dq = quat_from_axis_angle(omega, theta)
    return quat_normalize(quat_multiply(q_ned_from_body, dq))


def quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between two [w, x, y, z] unit quaternions."""
    q0 = quat_normalize(q0)
    q1 = quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    a = float(np.clip(alpha, 0.0, 1.0))
    if dot > 0.9995:
        return quat_normalize(q0 + a * (q1 - q0))
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sin_0 = np.sin(theta_0)
    theta = theta_0 * a
    s0 = np.cos(theta) - dot * np.sin(theta) / sin_0
    s1 = np.sin(theta) / sin_0
    return quat_normalize(s0 * q0 + s1 * q1)


def R_ned_from_nose(q_ned_from_copter: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping Nose FRD vectors to NED (ArduCopter 90-deg tailsitter)."""
    return quat_to_rotmat(q_ned_from_copter) @ R_COPTER_FROM_NOSE


def R_ned_from_nose_mode(
    q_ned_from_mav: np.ndarray, firmware_mode: FirmwareMode = "arducopter_90deg"
) -> np.ndarray:
    """Rotation matrix mapping Nose FRD vectors to NED for the given firmware mode."""
    if firmware_mode == "arduplane_tailsitter":
        return quat_to_rotmat(q_ned_from_mav)
    return R_ned_from_nose(q_ned_from_mav)


def R_ned_from_cam(q_ned_from_copter: np.ndarray) -> np.ndarray:
    """Rotation matrix mapping Camera RDF vectors to NED."""
    return R_ned_from_nose(q_ned_from_copter) @ R_NOSE_FROM_CAM


def R_ned_from_cam_mode(
    q_ned_from_mav: np.ndarray, firmware_mode: FirmwareMode = "arducopter_90deg"
) -> np.ndarray:
    """Rotation matrix mapping Camera RDF vectors to NED for the given firmware mode."""
    return R_ned_from_nose_mode(q_ned_from_mav, firmware_mode) @ R_NOSE_FROM_CAM


def nose_rates_to_copter_rates(
    p_n: float, q_n: float, r_n: float
) -> tuple[float, float, float]:
    """Map Nose FRD rates (roll_n, pitch_n, yaw_n) to Copter FRD rates (roll_c, pitch_c, yaw_c).

    Tailsitter 90-deg axis swap:
      body_roll_rate  (p_c) = +r_n  (cruise yaw is controlled by copter roll)
      body_pitch_rate (q_c) = +q_n  (cruise pitch is controlled by copter pitch)
      body_yaw_rate   (r_c) = -p_n  (cruise roll is controlled by copter yaw)
    """
    return (float(r_n), float(q_n), float(-p_n))


def copter_rates_to_nose_rates(
    p_c: float, q_c: float, r_c: float
) -> tuple[float, float, float]:
    """Inverse of nose_rates_to_copter_rates."""
    return (float(-r_c), float(q_c), float(p_c))


def nose_rates_to_mav_rates(
    p_n: float,
    q_n: float,
    r_n: float,
    firmware_mode: FirmwareMode = "arducopter_90deg",
) -> tuple[float, float, float]:
    """Map Nose FRD rates to MAVLink body rates for the selected firmware."""
    if firmware_mode == "arduplane_tailsitter":
        return (float(p_n), float(q_n), float(r_n))
    return nose_rates_to_copter_rates(p_n, q_n, r_n)


def mav_rates_to_nose_rates(
    p_m: float,
    q_m: float,
    r_m: float,
    firmware_mode: FirmwareMode = "arducopter_90deg",
) -> tuple[float, float, float]:
    """Map MAVLink body rates to Nose FRD rates for the selected firmware."""
    if firmware_mode == "arduplane_tailsitter":
        return (float(p_m), float(q_m), float(r_m))
    return copter_rates_to_nose_rates(p_m, q_m, r_m)


def pixel_to_cam_ray(u: float, v: float, intr: CameraIntrinsics) -> np.ndarray:
    """Convert pixel coordinates (u, v) to unit ray in Camera RDF."""
    ray = np.array(
        [(u - intr.cx) / intr.fx, (v - intr.cy) / intr.fy, 1.0], dtype=np.float64
    )
    return ray / np.linalg.norm(ray)


def cam_ray_to_ned(
    ray_cam: np.ndarray,
    q_ned_from_mav: np.ndarray,
    firmware_mode: FirmwareMode = "arducopter_90deg",
) -> np.ndarray:
    """Transform unit ray in Camera RDF to unit vector in NED."""
    v = R_ned_from_cam_mode(q_ned_from_mav, firmware_mode) @ np.asarray(
        ray_cam, dtype=np.float64
    )
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


def pixel_to_ned_ray(
    u: float,
    v: float,
    intr: CameraIntrinsics,
    q_ned_from_mav: np.ndarray,
    firmware_mode: FirmwareMode = "arducopter_90deg",
) -> np.ndarray:
    """Convert pixel (u, v) directly to unit LOS vector in NED."""
    return cam_ray_to_ned(
        pixel_to_cam_ray(u, v, intr), q_ned_from_mav, firmware_mode=firmware_mode
    )


def ned_dir_to_pixel(
    dir_ned: np.ndarray,
    q_ned_from_mav: np.ndarray,
    intr: CameraIntrinsics,
    min_z_cam: float = 1e-3,
    firmware_mode: FirmwareMode = "arducopter_90deg",
) -> tuple[float, float, bool]:
    """Project a 3D NED direction/offset vector into camera pixels (u, v, in_front)."""
    R_cam_from_ned = R_ned_from_cam_mode(q_ned_from_mav, firmware_mode).T
    v_cam = R_cam_from_ned @ np.asarray(dir_ned, dtype=np.float64)
    if v_cam[2] <= min_z_cam:
        return (float("nan"), float("nan"), False)
    u = intr.fx * (v_cam[0] / v_cam[2]) + intr.cx
    v = intr.fy * (v_cam[1] / v_cam[2]) + intr.cy
    return (float(u), float(v), True)


def quat_from_nose_ned_vectors(
    x_nose_ned: np.ndarray, up_hint_ned: np.ndarray | None = None
) -> np.ndarray:
    """Construct q_ned_from_copter given desired Nose +X_n direction in NED.

    Useful for initializing mid-air terminal scenarios without gimbal lock.
    """
    x_n = np.asarray(x_nose_ned, dtype=np.float64)
    x_n = x_n / np.linalg.norm(x_n)

    if up_hint_ned is None:
        up_hint_ned = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    # Nose +Y_n = normalize(up_hint x (-x_n)) = normalize(x_n x up_hint_ned)? Wait:
    # Check when x_n = North [1,0,0] and up_hint = Up [0,0,-1]:
    # We want +Y_n = East [0,1,0], +Z_n = Down [0,0,1].
    # [1,0,0] x [0,0,-1] = (0*(-1)-0*0, 0*0-1*(-1), 1*0-0*0) = [0, 1, 0] (+Y_n = East!).
    y_n = np.cross(x_n, up_hint_ned)
    if np.linalg.norm(y_n) < 1e-6:
        # Nose is nearly vertical; fall back to East as right wing hint
        y_n = np.cross(x_n, np.array([1.0, 0.0, 0.0], dtype=np.float64))
        if np.linalg.norm(y_n) < 1e-6:
            y_n = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    y_n = y_n / np.linalg.norm(y_n)
    z_n = np.cross(x_n, y_n)
    z_n = z_n / np.linalg.norm(z_n)

    R_n_from_ned_T = np.column_stack([x_n, y_n, z_n])  # R_ned_from_nose
    R_ned_from_c = R_n_from_ned_T @ R_NOSE_FROM_COPTER
    return rotmat_to_quat(R_ned_from_c)


def quat_from_nose_dir_for_mode(
    x_nose_ned: np.ndarray,
    firmware_mode: FirmwareMode = "arducopter_90deg",
    up_hint_ned: np.ndarray | None = None,
) -> np.ndarray:
    """Construct target MAVLink attitude quaternion q_ned_from_body for desired Nose +X_n."""
    q_copter = quat_from_nose_ned_vectors(x_nose_ned, up_hint_ned=up_hint_ned)
    if firmware_mode == "arduplane_tailsitter":
        return rotmat_to_quat(quat_to_rotmat(q_copter) @ R_COPTER_FROM_NOSE)
    return q_copter
