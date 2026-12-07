"""Standalone onboard MAVLink node for Raspberry Pi 5 / real ArduCopter SITL."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
import cv2
import yaml

from onboard.frames import CameraIntrinsics
from onboard.guidance.pn_guidance import TailsitterController
from onboard.mavlink_bridge import MavlinkBridge
from onboard.mission_fsm import EolkaMissionFSM
from sim.eolka_physics import EolkaParams


def main() -> None:
    parser = argparse.ArgumentParser(description="Eolka Onboard MAVLink Autonomy Node")
    parser.add_argument("--mavlink", default="udp:127.0.0.1:14550")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--camera-cfg", default="configs/camera_infiray_640_9mm.yaml")
    parser.add_argument("--eolka-cfg", default="configs/eolka_3kg.yaml")
    args = parser.parse_args()

    cam_cfg = yaml.safe_load(Path(args.camera_cfg).read_text(encoding="utf-8"))
    eolka_cfg = yaml.safe_load(Path(args.eolka_cfg).read_text(encoding="utf-8"))
    intr = CameraIntrinsics.from_dict(cam_cfg)
    params = EolkaParams.from_dict(eolka_cfg)

    controller = TailsitterController(
        mass_kg=params.mass_kg,
        max_thrust_n=params.max_thrust_n,
        cn_alpha_s=params.cn_alpha_s,
        cd0_s=params.cd0_s,
    )
    fsm = EolkaMissionFSM(
        intrinsics=intr,
        controller=controller,
        nav_gain=float(eolka_cfg.get("pn_nav_gain", 4.0)),
        max_lat_accel_g=float(eolka_cfg.get("max_lat_accel_g", 6.5)),
        cruise_speed_m_s=float(eolka_cfg.get("cruise_speed_m_s", 105.0)),
    )

    bridge = MavlinkBridge(args.mavlink)
    bridge.connect()
    bridge.arm_and_guided_nogps()

    cap = cv2.VideoCapture(args.camera_id)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, intr.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, intr.height)
    cap.set(cv2.CAP_PROP_FPS, cam_cfg.get("fps", 60))

    dt = 1.0 / float(cam_cfg.get("fps", 60))
    t0 = time.monotonic()
    prev = t0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.005)
                continue
            now = time.monotonic()
            dt_step = max(0.005, min(0.05, now - prev))
            prev = now
            bridge.poll_telemetry()
            dbg = fsm.step(
                time_s=now - t0,
                dt=dt_step,
                pos_ned=bridge.pos_ned,
                vel_ned=bridge.vel_ned,
                q_ned_from_copter=bridge.q_ned_from_copter,
                omega_copter=bridge.omega_copter,
                frame_bgr=frame,
            )
            bridge.send_attitude_target(dbg.cmd)
            _ = dt
    finally:
        cap.release()


if __name__ == "__main__":
    main()
