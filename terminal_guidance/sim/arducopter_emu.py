"""ArduCopter SET_ATTITUDE_TARGET emulator wrapping EolkaPhysics."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from sim.eolka_physics import EolkaParams, EolkaPhysics


@dataclass
class CopterTelemetry:
    time_s: float
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    q_ned_from_copter: np.ndarray
    omega_copter: np.ndarray
    specific_force_copter: np.ndarray
    thrust_norm: float


class ArduCopterEmulator:
    """Emulates ArduCopter GUIDED_NOGPS body-rate + thrust interface (ATC_ANGLE_BOOST=0)."""

    def __init__(
        self,
        params: EolkaParams | None = None,
        wind_ned: np.ndarray | None = None,
        telemetry_delay_frames: int = 1,
        seed: int = 0,
    ) -> None:
        self.physics = EolkaPhysics(params=params, wind_ned=wind_ned, seed=seed)
        self.telemetry_delay_frames = max(0, int(telemetry_delay_frames))
        self._telem_queue: deque[CopterTelemetry] = deque()
        self.last_cmd_rates_copter = np.zeros(3, dtype=np.float64)
        self.last_cmd_thrust_norm = 0.0

    def reset(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        omega_copter: np.ndarray | None = None,
        thrust_norm: float = 0.0,
        time_s: float = 0.0,
    ) -> None:
        thrust_n = float(np.clip(thrust_norm, 0.0, 1.0)) * self.physics.params.max_thrust_n
        self.physics.reset(
            pos_ned=pos_ned,
            vel_ned=vel_ned,
            q_ned_from_copter=q_ned_from_copter,
            omega_copter=omega_copter,
            thrust_n=thrust_n,
            time_s=time_s,
        )
        self._telem_queue.clear()
        self.last_cmd_rates_copter = np.zeros(3, dtype=np.float64)
        self.last_cmd_thrust_norm = float(np.clip(thrust_norm, 0.0, 1.0))
        t0 = self._build_telemetry()
        for _ in range(self.telemetry_delay_frames + 1):
            self._telem_queue.append(t0)

    def _build_telemetry(self) -> CopterTelemetry:
        s = self.physics.state
        q_meas, gyro, accel = self.physics.sample_imu()
        return CopterTelemetry(
            time_s=s.time_s,
            pos_ned=s.pos_ned.copy(),
            vel_ned=s.vel_ned.copy(),
            q_ned_from_copter=q_meas,
            omega_copter=gyro,
            specific_force_copter=accel,
            thrust_norm=s.thrust_n / self.physics.params.max_thrust_n,
        )

    def step_set_attitude_target(
        self,
        body_roll_rate: float,
        body_pitch_rate: float,
        body_yaw_rate: float,
        thrust_norm: float,
        dt: float,
    ) -> tuple[CopterTelemetry, list[tuple[float, np.ndarray]]]:
        """Execute one control tick matching MAVLink SET_ATTITUDE_TARGET (rates + thrust)."""
        rates = np.array(
            [body_roll_rate, body_pitch_rate, body_yaw_rate], dtype=np.float64
        )
        thrust_clipped = float(np.clip(thrust_norm, 0.0, 1.0))
        self.last_cmd_rates_copter = rates.copy()
        self.last_cmd_thrust_norm = thrust_clipped

        thrust_n = thrust_clipped * self.physics.params.max_thrust_n
        sub_traj = self.physics.step_rate_thrust(rates, thrust_n, dt)

        telem = self._build_telemetry()
        self._telem_queue.append(telem)
        delayed = (
            self._telem_queue.popleft()
            if len(self._telem_queue) > self.telemetry_delay_frames
            else telem
        )
        return delayed, sub_traj

    def get_telemetry(self) -> CopterTelemetry:
        """Return latest delayed telemetry packet without stepping."""
        return self._telem_queue[0] if self._telem_queue else self._build_telemetry()
