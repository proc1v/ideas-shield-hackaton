"""Unit tests for quaternion frames, tailsitter axis swap, and camera projection."""

import numpy as np
import pytest

from onboard.frames import (
    CameraIntrinsics,
    R_CAM_FROM_NOSE,
    R_COPTER_FROM_NOSE,
    R_NOSE_FROM_CAM,
    R_NOSE_FROM_COPTER,
    R_ned_from_cam,
    R_ned_from_nose,
    copter_rates_to_nose_rates,
    ned_dir_to_pixel,
    nose_rates_to_copter_rates,
    pixel_to_ned_ray,
    quat_from_axis_angle,
    quat_from_nose_ned_vectors,
    quat_integrate_body_rates,
    quat_to_rotmat,
    rotmat_to_quat,
)


def make_intrinsics() -> CameraIntrinsics:
    f = 9.1 / 0.012
    return CameraIntrinsics(width=640, height=512, fx=f, fy=f, cx=320.0, cy=256.0)


def test_fixed_rotation_matrices_proper_orthogonal():
    for R in (R_NOSE_FROM_COPTER, R_COPTER_FROM_NOSE, R_CAM_FROM_NOSE, R_NOSE_FROM_CAM):
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)


def test_hover_and_90deg_pitch_nose_directions():
    # Identity copter quaternion = hover upright: +X_c North, +Y_c East, +Z_c Down
    q_hover = np.array([1.0, 0.0, 0.0, 0.0])
    R_n_hover = R_ned_from_nose(q_hover)
    nose_forward_ned = R_n_hover @ np.array([1.0, 0.0, 0.0])
    # In hover, nose (+X_n = -Z_c) must point straight UP [0, 0, -1]
    np.testing.assert_allclose(nose_forward_ned, [0.0, 0.0, -1.0], atol=1e-12)

    # Pitch copter -90 deg around +Y_c (nose tilted forward toward North)
    q_pitched_north = quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), -np.pi / 2.0)
    R_n_cruise = R_ned_from_nose(q_pitched_north)
    np.testing.assert_allclose(R_n_cruise, np.eye(3), atol=1e-12)

    # Verify helper quat_from_nose_ned_vectors gives exact North horizontal flight
    q_helper = quat_from_nose_ned_vectors(np.array([1.0, 0.0, 0.0]))
    np.testing.assert_allclose(R_ned_from_nose(q_helper), np.eye(3), atol=1e-12)


def test_yaw_roll_rate_swap_and_no_gimbal_lock():
    p_n, q_n, r_n = 0.7, -0.4, 1.2
    p_c, q_c, r_c = nose_rates_to_copter_rates(p_n, q_n, r_n)
    # Yaw right in nose (+r_n) -> positive copter roll (+p_c)
    assert np.isclose(p_c, r_n)
    assert np.isclose(q_c, q_n)
    assert np.isclose(r_c, -p_n)

    p_n2, q_n2, r_n2 = copter_rates_to_nose_rates(p_c, q_c, r_c)
    np.testing.assert_allclose([p_n2, q_n2, r_n2], [p_n, q_n, r_n], atol=1e-12)

    # Start pitched at exact -90 deg (gimbal lock in Euler angles!) and yaw right
    q = quat_from_nose_ned_vectors(np.array([1.0, 0.0, 0.0]))
    omega_c = np.array(nose_rates_to_copter_rates(0.0, 0.0, 1.0))  # pure nose yaw right
    dt = 0.001
    for _ in range(500):  # 0.5 rad turn to East
        q = quat_integrate_body_rates(q, omega_c, dt)

    nose_fwd = R_ned_from_nose(q) @ np.array([1.0, 0.0, 0.0])
    # Should have rotated 0.5 rad toward East (+Y_ned), staying level (Z_ned ~ 0)
    np.testing.assert_allclose(
        nose_fwd, [np.cos(0.5), np.sin(0.5), 0.0], atol=1e-6
    )


def test_pixel_to_ray_and_back_roundtrip():
    intr = make_intrinsics()
    q = quat_from_nose_ned_vectors(np.array([0.8, 0.5, -0.2]))
    for u, v in [(320.0, 256.0), (100.0, 50.0), (600.0, 480.0)]:
        ray_ned = pixel_to_ned_ray(u, v, intr, q)
        assert np.isclose(np.linalg.norm(ray_ned), 1.0, atol=1e-12)
        u2, v2, in_front = ned_dir_to_pixel(ray_ned * 500.0, q, intr)
        assert in_front
        assert np.isclose(u2, u, atol=1e-9)
        assert np.isclose(v2, v, atol=1e-9)

    # Vector behind camera should report in_front=False
    nose_fwd = R_ned_from_nose(q) @ np.array([1.0, 0.0, 0.0])
    _, _, in_front = ned_dir_to_pixel(-nose_fwd * 100.0, q, intr)
    assert not in_front


def test_rotmat_quat_roundtrip_all_quadrants():
    rng = np.random.default_rng(42)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = quat_to_rotmat(q)
        q2 = rotmat_to_quat(R)
        R2 = quat_to_rotmat(q2)
        np.testing.assert_allclose(R2, R, atol=1e-11)
