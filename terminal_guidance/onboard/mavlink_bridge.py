"""MAVLink bridge for ArduPlane QuadPlane Tailsitter / ArduCopter SITL & hardware FC."""

from __future__ import annotations

import time
import numpy as np
from pymavlink import mavutil

from onboard.guidance.pn_guidance import GuidanceCommand


class MavlinkBridge:
    """Interfaces onboard autonomy stack with ArduPilot (Plane QuadPlane or Copter)."""

    def __init__(self, connection_str: str = "tcp:127.0.0.1:5760", baud: int = 921600) -> None:
        self.conn_str = connection_str
        self.baud = baud
        self.master = None
        self.q_ned_from_copter = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.omega_copter = np.zeros(3, dtype=np.float64)
        self.pos_ned = np.zeros(3, dtype=np.float64)
        self.vel_ned = np.zeros(3, dtype=np.float64)
        self.airspeed_m_s = 0.0
        self.climb_rate_m_s = 0.0
        self.throttle_pct = 0.0
        self.armed = False
        self.flight_mode = "UNKNOWN"
        self.last_att_time_s = 0.0
        self.last_pos_time_s = 0.0
        self.got_att = False
        self.got_pos = False
        self._mode_inv: dict[int, str] = {}

    def connect(self, timeout_s: float = 20.0) -> None:
        self.master = mavutil.mavlink_connection(self.conn_str, baud=self.baud)
        hb = self.master.wait_heartbeat(timeout=timeout_s)
        if hb is None:
            raise TimeoutError(f"No MAVLink heartbeat on {self.conn_str}")
        mapping = self.master.mode_mapping() or {}
        self._mode_inv = {v: k for k, v in mapping.items()}
        self._update_heartbeat(hb)

        # Request 60 Hz ATTITUDE_QUATERNION (31), LOCAL_POSITION_NED (32), VFR_HUD (74)
        for msg_id, hz in (
            (mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE_QUATERNION, 60),
            (mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, 60),
            (mavutil.mavlink.MAVLINK_MSG_ID_VFR_HUD, 30),
        ):
            self.master.mav.command_long_send(
                self.master.target_system,
                self.master.target_component,
                mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                0,
                msg_id,
                int(1e6 / hz),
                0,
                0,
                0,
                0,
                0,
            )

    def _update_heartbeat(self, msg) -> None:
        self.armed = bool(
            msg.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
        )
        if msg.custom_mode in self._mode_inv:
            self.flight_mode = self._mode_inv[msg.custom_mode]

    def wait_ready(self, timeout_s: float = 35.0) -> None:
        """Wait until EKF3 is outputting ATTITUDE_QUATERNION and LOCAL_POSITION_NED."""
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.poll_telemetry()
            if self.got_att and self.got_pos:
                if self.master is not None:
                    for msg_id in (
                        mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE_QUATERNION,
                        mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
                    ):
                        self.master.mav.command_long_send(
                            self.master.target_system,
                            self.master.target_component,
                            mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL,
                            0,
                            msg_id,
                            20000,
                            0,
                            0,
                            0,
                            0,
                            0,
                        )
                return
            time.sleep(0.02)
        raise TimeoutError(
            f"EKF telemetry timeout (att={self.got_att}, pos={self.got_pos})"
        )

    def set_mode(self, mode_name: str, wait_s: float = 3.0) -> bool:
        if self.master is None:
            raise RuntimeError("MavlinkBridge not connected")
        mapping = self.master.mode_mapping() or {}
        if mode_name not in mapping:
            raise ValueError(f"Unknown mode {mode_name!r}; available={list(mapping.keys())}")
        mode_id = mapping[mode_name]
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            self.master.mav.set_mode_send(
                self.master.target_system,
                mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
                mode_id,
            )
            self.poll_telemetry()
            if self.flight_mode == mode_name:
                return True
            time.sleep(0.05)
        return self.flight_mode == mode_name

    def arm(self, force: bool = True, wait_s: float = 5.0) -> bool:
        if self.master is None:
            raise RuntimeError("MavlinkBridge not connected")
        deadline = time.monotonic() + wait_s
        magic = 21196.0 if force else 0.0
        while time.monotonic() < deadline:
            self.master.mav.command_long_send(
                self.master.target_system,
                self.master.target_component,
                mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
                0,
                1.0,
                magic,
                0,
                0,
                0,
                0,
                0,
            )
            self.poll_telemetry()
            if self.armed:
                return True
            time.sleep(0.1)
        return self.armed

    def arm_and_guided_nogps(self) -> None:
        self.set_mode("GUIDED_NOGPS")
        self.arm(force=True)

    def send_rc_override(
        self,
        ch1: int = 65535,
        ch2: int = 65535,
        ch3: int = 65535,
        ch4: int = 65535,
    ) -> None:
        if self.master is None:
            return
        self.master.mav.rc_channels_override_send(
            self.master.target_system,
            self.master.target_component,
            int(ch1),
            int(ch2),
            int(ch3),
            int(ch4),
            65535,
            65535,
            65535,
            65535,
        )

    def clear_rc_override(self) -> None:
        self.send_rc_override(0, 0, 0, 0)

    def send_acro_rates_rc(
        self,
        cmd: GuidanceCommand,
        max_roll_dps: float = 120.0,
        max_pitch_dps: float = 180.0,
        max_yaw_dps: float = 120.0,
    ) -> None:
        """Map 3-axis body rates (rad/s) and thrust_norm [0, 1] to ArduPlane QACRO RC PWM."""
        roll_dps = float(np.degrees(cmd.body_roll_rate))
        pitch_dps = float(np.degrees(cmd.body_pitch_rate))
        yaw_dps = float(np.degrees(cmd.body_yaw_rate))

        ch1 = int(np.clip(1500.0 + 500.0 * (roll_dps / max_roll_dps), 1000.0, 2000.0))
        ch2 = int(np.clip(1500.0 + 500.0 * (pitch_dps / max_pitch_dps), 1000.0, 2000.0))
        ch3 = int(np.clip(1000.0 + 1000.0 * float(cmd.thrust_norm), 1000.0, 2000.0))
        ch4 = int(np.clip(1500.0 + 500.0 * (yaw_dps / max_yaw_dps), 1000.0, 2000.0))
        self.send_rc_override(ch1=ch1, ch2=ch2, ch3=ch3, ch4=ch4)

    def send_guided_position_ned(self, pos_ned: np.ndarray) -> None:
        """Command target position in LOCAL_NED while in GUIDED mode."""
        if self.master is None:
            return
        # Position only mask
        type_mask = 0b0000111111111000
        self.master.mav.set_position_target_local_ned_send(
            int(time.monotonic() * 1000) & 0xFFFFFFFF,
            self.master.target_system,
            self.master.target_component,
            mavutil.mavlink.MAV_FRAME_LOCAL_NED,
            type_mask,
            float(pos_ned[0]),
            float(pos_ned[1]),
            float(pos_ned[2]),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        )

    def poll_telemetry(self) -> None:
        if self.master is None:
            return
        while True:
            msg = self.master.recv_match(
                type=[
                    "HEARTBEAT",
                    "ATTITUDE_QUATERNION",
                    "LOCAL_POSITION_NED",
                    "VFR_HUD",
                ],
                blocking=False,
            )
            if msg is None:
                break
            mtype = msg.get_type()
            if mtype == "HEARTBEAT":
                # Ignore GCS heartbeats
                if getattr(msg, "type", 0) != mavutil.mavlink.MAV_TYPE_GCS:
                    self._update_heartbeat(msg)
            elif mtype == "ATTITUDE_QUATERNION":
                self.q_ned_from_copter = np.array(
                    [msg.q1, msg.q2, msg.q3, msg.q4], dtype=np.float64
                )
                self.omega_copter = np.array(
                    [msg.rollspeed, msg.pitchspeed, msg.yawspeed], dtype=np.float64
                )
                self.last_att_time_s = msg.time_boot_ms * 1e-3
                self.got_att = True
            elif mtype == "LOCAL_POSITION_NED":
                self.pos_ned = np.array([msg.x, msg.y, msg.z], dtype=np.float64)
                self.vel_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=np.float64)
                self.last_pos_time_s = msg.time_boot_ms * 1e-3
                self.got_pos = True
            elif mtype == "VFR_HUD":
                self.airspeed_m_s = float(msg.airspeed)
                self.climb_rate_m_s = float(msg.climb)
                self.throttle_pct = float(msg.throttle)

    def send_attitude_target(
        self,
        cmd: GuidanceCommand,
        use_quaternion: bool = False,
        use_yaw_rate_ff: bool = False,
    ) -> None:
        if self.master is None:
            return
        if use_quaternion:
            # 0b00000011: ignore roll/pitch rates, use target quaternion + body_yaw_rate + thrust
            # 0b00000111: ignore all body rates, use target quaternion + thrust
            type_mask = 0b00000011 if use_yaw_rate_ff else 0b00000111
            yaw_rate = float(cmd.body_yaw_rate) if use_yaw_rate_ff else 0.0
            q = cmd.target_quat_ned_from_body
            self.master.mav.set_attitude_target_send(
                int(time.monotonic() * 1000) & 0xFFFFFFFF,
                self.master.target_system,
                self.master.target_component,
                type_mask,
                [float(q[0]), float(q[1]), float(q[2]), float(q[3])],
                0.0,
                0.0,
                yaw_rate,
                float(np.clip(cmd.thrust_norm, 0.0, 1.0)),
            )
        else:
            # Ignore attitude quaternion (bit 7 = 128), use body rates + thrust
            type_mask = 0b10000000
            self.master.mav.set_attitude_target_send(
                int(time.monotonic() * 1000) & 0xFFFFFFFF,
                self.master.target_system,
                self.master.target_component,
                type_mask,
                [1.0, 0.0, 0.0, 0.0],
                float(cmd.body_roll_rate),
                float(cmd.body_pitch_rate),
                float(cmd.body_yaw_rate),
                float(np.clip(cmd.thrust_norm, 0.0, 1.0)),
            )
