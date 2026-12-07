"""Unit tests for IMU-derotated LOS estimator and 3D PN sign/convergence."""

import numpy as np

from onboard.frames import (
    CameraIntrinsics,
    ned_dir_to_pixel,
    nose_rates_to_copter_rates,
    quat_from_nose_ned_vectors,
    quat_integrate_body_rates,
)
from onboard.guidance.los_estimator import InertialLosEstimator
from onboard.guidance.pn_guidance import TailsitterController, compute_pn_accel


def make_intrinsics() -> CameraIntrinsics:
    f = 9.1 / 0.012
    return CameraIntrinsics(width=640, height=512, fx=f, fy=f, cx=320.0, cy=256.0)


def test_imu_derotation_cancels_ownship_rotation():
    intr = make_intrinsics()
    los_est = InertialLosEstimator(intrinsics=intr)

    # Stationary target at +North, camera initially pointing North, then yawing/pitching rapidly
    target_dir_ned = np.array([1.0, 0.05, -0.02])
    target_dir_ned /= np.linalg.norm(target_dir_ned)
    q = quat_from_nose_ned_vectors(np.array([1.0, 0.0, 0.0]))
    omega_c = np.array(nose_rates_to_copter_rates(0.5, -0.6, 0.9))  # fast multi-axis maneuver

    dt = 1.0 / 60.0
    for _ in range(40):
        u, v, in_front = ned_dir_to_pixel(target_dir_ned * 500.0, q, intr)
        assert in_front
        est = los_est.update(u, v, q, dt=dt, measured=True)
        q = quat_integrate_body_rates(q, omega_c, dt)

    # After settling, inertial LOS rate on stationary target must be near zero despite 1.2 rad/s maneuver
    assert est.los_rate_rad_s < 0.03
    np.testing.assert_allclose(est.los_ned, target_dir_ned, atol=1e-2)


def test_pn_sign_and_copter_roll_yaw_mapping():
    # Interceptor flying North (+X), target ahead (+X) moving East (+Y)
    vel_m = np.array([100.0, 0.0, 0.0])
    r_los = np.array([1.0, 0.0, 0.0])
    r_dot = np.array([0.0, 0.05, 0.0])  # moving East (+Y)
    omega_los = np.cross(r_los, r_dot)  # [0, 0, +0.05] (Down)

    a_cmd = compute_pn_accel(
        vel_m_ned=vel_m,
        los_ned=r_los,
        omega_los_ned=omega_los,
        nav_gain=4.0,
        vc_m_s=100.0,
    )
    # Must accelerate East (+Y) and slightly Up (-Z) for gravity compensation
    assert a_cmd[1] > 15.0
    assert a_cmd[2] < -5.0

    # Mapping East (+Y) accel in level North flight must produce POSITIVE copter roll rate (yaw right!)
    ctrl = TailsitterController()
    q_north = quat_from_nose_ned_vectors(np.array([1.0, 0.0, 0.0]))
    cmd = ctrl.accel_to_copter_cmd(
        a_lat_cmd_ned=a_cmd,
        vel_ned=vel_m,
        alt_m=800.0,
        q_ned_from_copter=q_north,
        thrust_norm=0.5,
    )
    assert cmd.body_roll_rate > 0.2
    assert cmd.body_pitch_rate > 0.0  # pitching slightly up against gravity
