"""ArduPilot JSON SITL UDP bridge (port 9002) connecting ArduCopter SITL to EolkaPhysics."""

from __future__ import annotations

import json
import socket
import struct
import numpy as np

from onboard.frames import quat_to_rotmat
from sim.eolka_physics import EolkaParams, EolkaPhysics


def rotmat_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    """Convert R_ned_from_copter to ArduPilot Euler (roll, pitch, yaw) in rad."""
    sy = -np.clip(R[2, 0], -1.0, 1.0)
    pitch = float(np.arcsin(sy))
    if abs(abs(sy) - 1.0) < 1e-6:
        roll = 0.0
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
    else:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


class ArduCopterJsonBridge:
    """Implements ArduPilot SITL --model JSON protocol over UDP."""

    def __init__(
        self,
        listen_host: str = "0.0.0.0",
        listen_port: int = 9002,
        params: EolkaParams | None = None,
    ) -> None:
        self.physics = EolkaPhysics(params=params)
        self.physics.reset(
            pos_ned=np.zeros(3),
            vel_ned=np.zeros(3),
            q_ned_from_copter=np.array([1.0, 0.0, 0.0, 0.0]),
        )
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind((listen_host, listen_port))
        self.last_frame_count = -1

    @staticmethod
    def _pwm_to_norm(pwm: int) -> float:
        return float(np.clip((pwm - 1000.0) / 1000.0, 0.0, 1.0))

    def _mix_quad_x_pwm_to_rate_thrust(
        self, pwm: tuple[int, ...]
    ) -> tuple[np.ndarray, float]:
        """Map ArduCopter Quad-X motor PWMs (ch 1..4) into thrust + rate commands."""
        m = [self._pwm_to_norm(p) for p in pwm[:4]]
        avg_thr = 0.25 * sum(m)
        # Quad-X mixing: M1=FR, M2=BL, M3=FL, M4=BR
        roll_diff = (m[2] + m[1]) - (m[0] + m[3])
        pitch_diff = (m[0] + m[2]) - (m[1] + m[3])
        yaw_diff = (m[0] + m[1]) - (m[2] + m[3])
        max_r = self.physics.params.max_rate_rad_s
        omega_cmd = np.array(
            [
                np.clip(roll_diff * max_r * 1.5, -max_r, max_r),
                np.clip(pitch_diff * max_r * 1.5, -max_r, max_r),
                np.clip(yaw_diff * max_r * 1.0, -max_r, max_r),
            ],
            dtype=np.float64,
        )
        thrust_n = avg_thr * self.physics.params.max_thrust_n
        return omega_cmd, thrust_n

    def run_forever(self) -> None:
        print("ArduPilot JSON SITL bridge listening on UDP...")
        while True:
            data, addr = self.sock.recvfrom(1024)
            if len(data) < 40:
                continue
            magic, frame_rate, frame_count, *pwm = struct.unpack("<HHI16H", data[:40])
            if magic != 18458:
                continue

            if frame_count != self.last_frame_count:
                dt = 1.0 / max(1, frame_rate)
                omega_cmd, thrust_n = self._mix_quad_x_pwm_to_rate_thrust(tuple(pwm))
                self.physics.step_rate_thrust(omega_cmd, thrust_n, dt)
                self.last_frame_count = frame_count

            s = self.physics.state
            R = quat_to_rotmat(s.q_ned_from_copter)
            roll, pitch, yaw = rotmat_to_euler_zyx(R)
            payload = {
                "timestamp": s.time_s,
                "imu": {
                    "gyro": s.omega_copter.tolist(),
                    "accel_body": s.specific_force_copter.tolist(),
                },
                "position": s.pos_ned.tolist(),
                "attitude": [roll, pitch, yaw],
                "velocity": s.vel_ned.tolist(),
            }
            self.sock.sendto((json.dumps(payload) + "\n").encode("utf-8"), addr)


if __name__ == "__main__":
    ArduCopterJsonBridge().run_forever()
