"""Tests for interactive drone view hooks, 1 km radar->detection handover, and plugins."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from onboard.frames import CameraIntrinsics
from onboard.guidance.pn_guidance import TailsitterController
from onboard.mission_fsm import EolkaMissionFSM, MissionPhase
from onboard.vision.custom_template import (
    ExampleCustomDetector,
    ExampleCustomTracker,
    load_plugin,
)
from onboard.vision.detector import BaseTargetDetector, Detection
from sim.camera_renderer import render_hud
from sim.radar_sim import RadarTrack
from sim.world import load_yaml, run_simulation


def _make_intr() -> CameraIntrinsics:
    return CameraIntrinsics(width=640, height=512, fx=758.333333, fy=758.333333, cx=320.0, cy=256.0)


class _SpyDetector(BaseTargetDetector):
    def __init__(self) -> None:
        self.calls: list[tuple[int, int, int, int] | None] = []

    def detect(
        self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None
    ) -> list[Detection]:
        self.calls.append(roi)
        return [
            Detection(
                u=320.0,
                v=256.0,
                bbox=(316, 252, 324, 260),
                area_px=16.0,
                snr=9.5,
                confidence=0.95,
            )
        ]


def test_1km_radar_to_detection_handover_threshold():
    intr = _make_intr()
    det = _SpyDetector()
    fsm = EolkaMissionFSM(
        intrinsics=intr,
        controller=TailsitterController(firmware_mode="arducopter_90deg"),
        detector=det,
        handover_range_m=1000.0,
        start_phase=MissionPhase.TRANSITION_MIDCOURSE,
        assigned_track_id=1,
        firmware_mode="arducopter_90deg",
    )
    frame = np.zeros((512, 640, 3), dtype=np.uint8)
    pos = np.array([0.0, 0.0, -700.0])
    vel = np.array([90.0, 0.0, 0.0])
    q_lvl = np.array([1.0, 0.0, 0.0, 0.0])
    omega = np.zeros(3)

    # 1200 m > 1000 m -> must stay in RADAR trajectory (TRANSITION_MIDCOURSE), detector NOT called
    fsm.update_radar([RadarTrack(1, 0.0, np.array([1200.0, 0.0, -700.0]), np.array([0.0, 40.0, 0.0]))])
    dbg_far = fsm.step(0.0, 1.0 / 60.0, pos, vel, q_lvl, omega, frame)
    assert dbg_far.phase == MissionPhase.TRANSITION_MIDCOURSE
    assert len(det.calls) == 0

    # 995 m <= 1000 m -> must transition to OPTICAL_HANDOVER at <= 1 km
    fsm.update_radar([RadarTrack(1, 0.1, np.array([995.0, 0.0, -700.0]), np.array([0.0, 40.0, 0.0]))])
    dbg_hand = fsm.step(0.1, 1.0 / 60.0, pos, vel, q_lvl, omega, frame)
    assert dbg_hand.phase == MissionPhase.OPTICAL_HANDOVER

    # Next tick inside OPTICAL_HANDOVER runs detector immediately and locks after 3 hits
    for k in range(3):
        dbg_now = fsm.step(0.1 + (k + 1) / 60.0, 1.0 / 60.0, pos, vel, q_lvl, omega, frame)
    assert len(det.calls) >= 3
    assert dbg_now.phase == MissionPhase.TERMINAL_OPTICAL_PN
    assert len(dbg_now.detections) == 1


def test_plugin_loader_and_fast_callback_end_to_end():
    root = Path(__file__).resolve().parent.parent
    cam_cfg = load_yaml(root / "configs/camera_infiray_640_9mm.yaml")
    intr = CameraIntrinsics.from_dict(cam_cfg)
    det = load_plugin("onboard.vision.custom_template:ExampleCustomDetector", intrinsics=intr)
    trk = load_plugin(
        "onboard.vision.custom_template:ExampleCustomTracker",
        intrinsics=intr,
        firmware_mode="arducopter_90deg",
    )
    assert isinstance(det, ExampleCustomDetector)
    assert isinstance(trk, ExampleCustomTracker)

    sc = load_yaml(root / "configs/scenarios/molniya_terminal_only.yaml")
    seen_phases: list[str] = []
    seen_det_frames = 0

    def _cb(raw: np.ndarray, hud: np.ndarray, info: dict) -> bool:
        nonlocal seen_det_frames
        assert raw.shape == (512, 640, 3)
        assert hud.shape == (512, 640, 3)
        seen_phases.append(str(info["raw_phase"]))
        if info.get("detections"):
            seen_det_frames += 1
        return True

    res = run_simulation(
        sc,
        camera_cfg=cam_cfg,
        detector=det,
        tracker=trk,
        handover_range_m=1000.0,
        frame_callback=_cb,
    )
    assert res.hit
    assert "TERMINAL_OPTICAL_PN" in seen_phases
    assert seen_det_frames > 10


def test_render_hud_draws_badges_and_detections():
    blank = np.zeros((512, 640, 3), dtype=np.uint8)
    det = Detection(u=300.0, v=240.0, bbox=(296, 236, 304, 244), area_px=12.0, snr=8.2, confidence=0.9)
    for phase, locked in (
        ("TRANSITION_MIDCOURSE", False),
        ("OPTICAL_HANDOVER", False),
        ("TERMINAL_OPTICAL_PN", True),
    ):
        out = render_hud(
            blank,
            {
                "phase": phase,
                "time_s": 5.0,
                "range_m": 850.0,
                "vc_m_s": 100.0,
                "speed_kmh": 360.0,
                "alt_m": 700.0,
                "g_load": 3.5,
                "roi": (220, 180, 360, 320),
                "cue_uv": (305.0, 245.0),
                "detections": [det],
                "handover_range_m": 1000.0,
                "track_uv": (300.0, 240.0),
                "optical_locked": locked,
                "copter_rates": (0.1, -0.2, 0.05),
                "thrust_norm": 0.8,
                "los_rate_deg_s": 1.2,
            },
        )
        assert out.shape == blank.shape
        assert out.sum() > 0
