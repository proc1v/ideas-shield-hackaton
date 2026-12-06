"""Unit tests for ArduPlane tailsitter mode, IMU delay buffer, and FOV-constrained PN."""

import numpy as np

from onboard.frames import (
    CameraIntrinsics,
    R_ned_from_nose_mode,
    ned_dir_to_pixel,
    nose_rates_to_mav_rates,
    quat_from_nose_dir_for_mode,
    quat_integrate_body_rates,
)
from onboard.guidance.los_estimator import ImuHistoryBuffer, InertialLosEstimator
from onboard.guidance.pn_guidance import compute_pn_accel


def make_intrinsics() -> CameraIntrinsics:
    f = 9.1 / 0.012
    return CameraIntrinsics(width=640, height=512, fx=f, fy=f, cx=320.0, cy=256.0)


def test_arduplane_tailsitter_identity_frames_and_rates():
    # Nose pointing East [0, 1, 0] in both modes
    dir_east = np.array([0.0, 1.0, 0.0])
    q_plane = quat_from_nose_dir_for_mode(dir_east, firmware_mode="arduplane_tailsitter")
    q_copter = quat_from_nose_dir_for_mode(dir_east, firmware_mode="arducopter_90deg")

    R_p = R_ned_from_nose_mode(q_plane, firmware_mode="arduplane_tailsitter")
    R_c = R_ned_from_nose_mode(q_copter, firmware_mode="arducopter_90deg")
    np.testing.assert_allclose(R_p, R_c, atol=1e-12)
    np.testing.assert_allclose(R_p[:, 0], dir_east, atol=1e-12)

    # ArduPlane tailsitter uses Nose FRD rates directly (identity)
    assert nose_rates_to_mav_rates(0.5, -0.3, 1.1, "arduplane_tailsitter") == (0.5, -0.3, 1.1)
    assert nose_rates_to_mav_rates(0.5, -0.3, 1.1, "arducopter_90deg") == (1.1, -0.3, -0.5)


def test_imu_history_buffer_compensates_50ms_latency():
    intr = make_intrinsics()
    los_est = InertialLosEstimator(intrinsics=intr, firmware_mode="arduplane_tailsitter")
    buf = ImuHistoryBuffer()

    target_dir = np.array([1.0, 0.04, -0.02])
    target_dir /= np.linalg.norm(target_dir)
    q = quat_from_nose_dir_for_mode(np.array([1.0, 0.0, 0.0]), "arduplane_tailsitter")
    omega_fast = np.array([0.6, -0.8, 1.7])  # > 1.9 rad/s multi-axis rotation

    dt = 1.0 / 60.0
    delay_s = 0.050  # 50 ms Hailo/camera pipeline delay
    frames = []
    for k in range(50):
        t = k * dt
        buf.push(t, q)
        u, v, in_front = ned_dir_to_pixel(
            target_dir * 400.0, q, intr, firmware_mode="arduplane_tailsitter"
        )
        assert in_front
        frames.append((t, u, v))
        q = quat_integrate_body_rates(q, omega_fast, dt)

    # Feed delayed frames using timestamped IMU lookup (t_frame = t_now - delay)
    est = None
    for k in range(3, len(frames)):
        t_now = frames[k][0]
        _, u_del, v_del = frames[k - 3]  # 50 ms old pixel
        q_at_capture = buf.get_quat_at(t_now - delay_s)
        assert q_at_capture is not None
        est = los_est.update(u_del, v_del, q_at_capture, dt=dt, measured=True)

    assert est is not None and est.valid
    assert est.los_rate_rad_s < 0.05
    np.testing.assert_allclose(est.los_ned, target_dir, atol=1.5e-2)


def test_fov_constrained_pn_bias_and_close_range_fadeout():
    vel = np.array([86.0, 0.0, 0.0])  # 310 km/h North
    # Target 21 deg East off velocity (above 19 deg soft threshold for max_off_boresight=22.0)
    ang = np.radians(21.0)
    los = np.array([np.cos(ang), np.sin(ang), 0.0])

    # Zero LOS rate -> FOV bias pulls East (+Y)
    a_mid = compute_pn_accel(
        vel_m_ned=vel,
        los_ned=los,
        omega_los_ned=np.zeros(3),
        max_off_boresight_deg=22.0,
        fov_bias_gain=1.5,
    )
    assert a_mid[1] > 5.0

    # Large LOS rate (>= 0.20 rad/s) -> FOV bias fades out to 0, leaving only gravity comp
    a_close = compute_pn_accel(
        vel_m_ned=vel,
        los_ned=los,
        omega_los_ned=np.array([0.0, 0.0, 0.25]),
        nav_gain=0.0,
        max_off_boresight_deg=22.0,
        fov_bias_gain=1.5,
    )
    assert abs(a_close[1]) < 1e-6
