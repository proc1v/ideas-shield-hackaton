"""Unit tests for small-target optical detection and gyro-aided tracking."""

import numpy as np

from onboard.frames import CameraIntrinsics, quat_from_nose_ned_vectors
from onboard.vision.detector import ContrastSmallTargetDetector
from onboard.vision.tracker import OpticalTracker
from sim.camera_renderer import NoseCameraRenderer
from sim.target_sim import TargetSimulator, TargetSpec


def make_intrinsics() -> CameraIntrinsics:
    f = 9.1 / 0.012
    return CameraIntrinsics(width=640, height=512, fx=f, fy=f, cx=320.0, cy=256.0)


def test_detect_molniya_at_800m_and_150m_with_clouds():
    intr = make_intrinsics()
    renderer = NoseCameraRenderer(intr, enable_clouds=True, noise_std=2.0, seed=11)
    detector = ContrastSmallTargetDetector()
    q = quat_from_nose_ned_vectors(np.array([1.0, 0.0, 0.0]))

    for dist_m in (800.0, 150.0):
        tgt_sim = TargetSimulator(
            [
                TargetSpec(
                    target_id=1,
                    pos_ned=np.array([dist_m, 45.0, -820.0]),
                    vel_ned=np.array([0.0, 50.0, 0.0]),
                )
            ]
        )
        out = renderer.render(
            cam_pos_ned=np.array([0.0, 0.0, -800.0]),
            q_ned_from_copter=q,
            target_sim=tgt_sim,
        )
        tr = out.truths[0]
        assert tr.in_frame
        roi = (int(tr.u - 60), int(tr.v - 60), int(tr.u + 60), int(tr.v + 60))
        dets = detector.detect(out.frame_bgr, roi=roi)
        assert len(dets) >= 1, f"No detection at {dist_m} m"
        best = min(dets, key=lambda d: np.hypot(d.u - tr.u, d.v - tr.v))
        err = np.hypot(best.u - tr.u, best.v - tr.v)
        assert err < 1.5, f"Centroid error {err:.2f} px too large at {dist_m} m"


def test_tracker_confirms_and_ignores_distant_distractor():
    intr = make_intrinsics()
    tracker = OpticalTracker(intrinsics=intr, confirm_m=3, confirm_n=5, gate_radius_px=40.0)
    from onboard.vision.detector import Detection

    dt = 1.0 / 60.0
    for step in range(6):
        dets = [
            # Distant distractor (e.g. second UAV or cloud edge)
            Detection(u=120.0, v=110.0, bbox=(118, 108, 122, 112), area_px=9.0, snr=15.0, confidence=0.9),
            # Tracked target near cue (330, 260) moving gently right
            Detection(u=330.0 + step * 1.2, v=260.0, bbox=(328, 258, 332, 262), area_px=6.0, snr=8.0, confidence=0.6),
        ]
        out = tracker.update(dets, dt=dt, cue_uv=(330.0, 260.0) if step == 0 else None)

    assert out.locked
    assert abs(out.u - (330.0 + 5 * 1.2)) < 2.0
    assert abs(out.v - 260.0) < 2.0
