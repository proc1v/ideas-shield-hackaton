"""Interactive live nose-camera drone view with pluggable detector/tracker & 1 km handover."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
import cv2
import numpy as np

from eval.run_arduplane_sitl import run_arduplane_sitl_mission
from onboard.frames import CameraIntrinsics, FirmwareMode
from onboard.vision.custom_template import load_plugin
from onboard.vision.detector import BaseTargetDetector
from onboard.vision.tracker import BaseTargetTracker
from sim.world import load_yaml, run_simulation


class _LiveViewController:
    """Handles interactive display, hotkeys, and handover logging during simulation."""

    def __init__(
        self,
        scale: float = 1.5,
        fps_limit: float = 60.0,
        headless: bool = False,
        window_name: str = "Eolka Nose Camera View (640x512)",
    ) -> None:
        self.scale = float(max(0.25, scale))
        self.fps_limit = float(max(0.0, fps_limit))
        self.headless = bool(headless)
        self.window_name = window_name
        self.show_hud = True
        self.paused = False
        self.last_phase: str | None = None
        self.handover_logged = False
        self.terminal_logged = False
        self._last_draw_t = time.perf_counter()

    def _draw(self, raw_bgr: np.ndarray, hud_bgr: np.ndarray) -> np.ndarray:
        img = hud_bgr if self.show_hud else raw_bgr
        if abs(self.scale - 1.0) > 1e-3:
            w = int(round(img.shape[1] * self.scale))
            h = int(round(img.shape[0] * self.scale))
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
        if not self.show_hud:
            cv2.putText(
                img,
                "RAW CAMERA (press H for HUD)",
                (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )
        return img

    def on_frame(self, raw_bgr: np.ndarray, hud_bgr: np.ndarray, hud_dict: dict) -> bool:
        raw_phase = str(hud_dict.get("raw_phase", hud_dict.get("phase", "")))
        rng = float(hud_dict.get("range_m", 0.0))
        t_s = float(hud_dict.get("time_s", 0.0))

        if not self.handover_logged and raw_phase == "OPTICAL_HANDOVER":
            print(
                f"[HANDOVER] Radar Trajectory -> Optical Detection at "
                f"range={rng:.1f} m (T+{t_s:.2f}s)",
                flush=True,
            )
            self.handover_logged = True
        if not self.terminal_logged and raw_phase == "TERMINAL_OPTICAL_PN":
            print(
                f"[LOCKED]   Optical Tracker Locked (Terminal PN) at "
                f"range={rng:.1f} m (T+{t_s:.2f}s)",
                flush=True,
            )
            self.terminal_logged = True
        self.last_phase = raw_phase

        if self.headless:
            return True

        while True:
            disp = self._draw(raw_bgr, hud_bgr)
            cv2.imshow(self.window_name, disp)
            wait_ms = 1
            if not self.paused and self.fps_limit > 0.0:
                target_dt = 1.0 / self.fps_limit
                elapsed = time.perf_counter() - self._last_draw_t
                rem = target_dt - elapsed
                if rem > 0.001:
                    wait_ms = max(1, int(rem * 1000.0))
            key = cv2.waitKey(0 if self.paused else wait_ms) & 0xFF
            self._last_draw_t = time.perf_counter()

            if key in (ord("q"), ord("Q"), 27):
                return False
            if key in (ord("h"), ord("H")):
                self.show_hud = not self.show_hud
                continue
            if key == 32:  # Space
                self.paused = not self.paused
                continue
            if self.paused and key in (ord("n"), ord("N")):
                return True
            if not self.paused:
                return True

    def close(self) -> None:
        if not self.headless:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Interactive Drone Nose-Camera View with Pluggable Detector/Tracker"
    )
    parser.add_argument("--backend", choices=("fast", "arduplane"), default="fast")
    parser.add_argument("--scenario", default="configs/scenarios/molniya_perp_350.yaml")
    parser.add_argument("--handover-range", type=float, default=1000.0)
    parser.add_argument(
        "--radar-mode",
        choices=("cartesian", "spherical_ekf"),
        default=None,
        help="Override radar model/tracker ('spherical_ekf' uses teammate EKF)",
    )
    parser.add_argument(
        "--ekf-mode",
        choices=("ekf", "converted"),
        default=None,
        help="Kalman filter variant when radar-mode is spherical_ekf",
    )
    parser.add_argument(
        "--turn-rate-deg-s",
        type=float,
        default=None,
        help="Optional coordinated horizontal turn rate (deg/s) for target",
    )
    parser.add_argument("--detector", default=None, help="Optional plugin 'module:ClassName'")
    parser.add_argument("--tracker", default=None, help="Optional plugin 'module:ClassName'")
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--fps-limit", type=float, default=60.0)
    parser.add_argument("--save-video", default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--alt", type=float, default=700.0)
    parser.add_argument("--tgt-speed-kmh", type=float, default=170.0)
    parser.add_argument("--cross-deg", type=float, default=90.0)
    parser.add_argument("--speedup", type=int, default=2)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    cam_dict = load_yaml(root / "configs/camera_infiray_640_9mm.yaml")
    intr = CameraIntrinsics.from_dict(cam_dict)
    fw_mode: FirmwareMode = (
        "arduplane_tailsitter" if args.backend == "arduplane" else "arducopter_90deg"
    )

    detector: BaseTargetDetector | None = (
        load_plugin(args.detector, intrinsics=intr, firmware_mode=fw_mode)
        if args.detector
        else None
    )
    tracker: BaseTargetTracker | None = (
        load_plugin(args.tracker, intrinsics=intr, firmware_mode=fw_mode)
        if args.tracker
        else None
    )

    viewer = _LiveViewController(
        scale=args.scale,
        fps_limit=args.fps_limit,
        headless=args.headless,
    )
    if not args.headless:
        print("Controls: [Space] Pause/Resume  [N] Step Frame  [H] Toggle HUD  [Q/Esc] Quit")

    active_radar_mode = args.radar_mode
    try:
        if args.backend == "fast":
            sc_path = Path(args.scenario)
            if not sc_path.is_absolute():
                sc_path = root / sc_path
            sc_cfg = load_yaml(sc_path)
            if active_radar_mode is None:
                active_radar_mode = str(sc_cfg.get("radar", {}).get("mode", "cartesian"))
            if args.turn_rate_deg_s is not None and sc_cfg.get("targets"):
                sc_cfg["targets"][0]["turn_rate_deg_s"] = float(args.turn_rate_deg_s)
            res = run_simulation(
                scenario_cfg=sc_cfg,
                camera_cfg=cam_dict,
                save_video_path=args.save_video,
                detector=detector,
                tracker=tracker,
                handover_range_m=args.handover_range,
                radar_mode=args.radar_mode,
                ekf_mode=args.ekf_mode,
                frame_callback=viewer.on_frame,
            )
            sr = res
            echelon_str = "N/A (fast emu)"
        else:
            active_radar_mode = args.radar_mode or "cartesian"
            ap_res = run_arduplane_sitl_mission(
                target_alt_m=args.alt,
                target_speed_kmh=args.tgt_speed_kmh,
                crossing_deg=args.cross_deg,
                speedup=args.speedup,
                save_video_path=args.save_video,
                name="live_arduplane_view",
                handover_range_m=args.handover_range,
                radar_mode=active_radar_mode,
                ekf_mode=args.ekf_mode or "ekf",
                target_turn_rate_deg_s=args.turn_rate_deg_s or 0.0,
                detector=detector,
                tracker=tracker,
                frame_callback=viewer.on_frame,
            )
            sr = ap_res.sim_result
            echelon_str = (
                f"{ap_res.echelon_reached} (max alt {ap_res.max_alt_m:.1f} m, "
                f"modes {'->'.join(ap_res.modes_visited)})"
            )
    finally:
        viewer.close()

    print("=" * 64)
    print(f"Live Drone View Summary ({args.backend}):")
    print(f"  Outcome:             {'HIT' if sr.hit else 'MISS'}")
    print(f"  CPA Miss Distance:   {sr.cpa_m:.3f} m (at t={sr.cpa_time_s:.2f} s)")
    print(f"  Radar Mode:          {active_radar_mode}")
    print(f"  Handover Threshold:  {args.handover_range:.1f} m")
    print(f"  Optical Lock Range:  {sr.optical_lock_first_range_m:.1f} m ({sr.optical_lock_pct_terminal:.1f}%)")
    print(f"  Max Speed:           {sr.max_speed_kmh:.1f} km/h")
    print(f"  Echelon Status:      {echelon_str}")
    if args.save_video:
        print(f"  Saved Video:         {args.save_video}")
    print("=" * 64)


if __name__ == "__main__":
    main()
