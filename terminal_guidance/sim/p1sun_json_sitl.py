"""6-DoF rigid-body & aerodynamic JSON SITL server for ArduPlane QuadPlane Tailsitter."""

from __future__ import annotations

from dataclasses import dataclass
import json
import socket
import struct
import threading
import time
import numpy as np

from onboard.frames import (
    quat_from_axis_angle,
    quat_integrate_body_rates,
    quat_normalize,
    quat_to_rotmat,
)
from sim.eolka_physics import GRAVITY_M_S2, air_density_kg_m3


def rotmat_to_euler_zyx(R: np.ndarray) -> tuple[float, float, float]:
    sy = -np.clip(R[2, 0], -1.0, 1.0)
    pitch = float(np.arcsin(sy))
    if abs(abs(sy) - 1.0) < 1e-6:
        roll = 0.0
        yaw = float(np.arctan2(-R[0, 1], R[1, 1]))
    else:
        roll = float(np.arctan2(R[2, 1], R[2, 2]))
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    return roll, pitch, yaw


@dataclass
class JsonSitlSnapshot:
    time_s: float
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    q_ned_from_fw: np.ndarray
    omega_fw: np.ndarray
    specific_force_fw: np.ndarray
    motor_norm: np.ndarray


class P1SunJsonSitlServer:
    """Thread-safe 6-DoF torque-driven physics backend for ArduPlane --model JSON."""

    def __init__(
        self,
        listen_host: str = "0.0.0.0",
        listen_port: int = 9002,
        wind_ned: np.ndarray | None = None,
        max_thrust_per_motor_n: float = 33.0,
        v_zero_thrust_m_s: float | None = 195.0,
    ) -> None:
        self.listen_host = listen_host
        self.listen_port = int(listen_port)
        self.wind_ned = (
            np.asarray(wind_ned, dtype=np.float64)
            if wind_ned is not None
            else np.zeros(3, dtype=np.float64)
        )
        self.max_thrust_per_motor_n = float(max_thrust_per_motor_n)
        self.v_zero_thrust_m_s = v_zero_thrust_m_s

        # Physical parameters matching P1-SUN 3D mesh & battery data
        self.mass_kg = 3.0
        self.inertia_diag = np.array([0.034173, 0.073584, 0.074232], dtype=np.float64)
        self.inertia_inv = 1.0 / self.inertia_diag
        self.cd0_s = 0.0050
        self.cn_alpha_s = 0.275
        self.k_induced = 0.14
        self.s_ref_m2 = 0.08
        self.alpha_max_rad = 0.35
        self.tau_motor_s = 0.025
        self.arm_y = 0.179
        self.arm_z = 0.171
        self.k_roll_torque = 0.065
        self.aero_rot_damp = np.array([0.09, 0.16, 0.16], dtype=np.float64)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._sock: socket.socket | None = None
        self.packet_count = 0
        self.substep_history: list[tuple[float, np.ndarray]] = []
        self.reset()

    def reset(self, wind_ned: np.ndarray | None = None) -> None:
        with self._lock:
            if wind_ned is not None:
                self.wind_ned = np.asarray(wind_ned, dtype=np.float64).copy()
            self.time_s = 0.0
            self.pos_ned = np.zeros(3, dtype=np.float64)
            self.vel_ned = np.zeros(3, dtype=np.float64)
            # Upright on tail: pitch +89.5 deg around +Y_fw so nose +X_fw points straight UP (-Z_ned)
            self.q_ned_from_fw = quat_from_axis_angle(
                np.array([0.0, 1.0, 0.0]), np.radians(89.5)
            )
            self.omega_fw = np.zeros(3, dtype=np.float64)
            self.motor_norm = np.zeros(4, dtype=np.float64)
            self.specific_force_fw = np.array([-GRAVITY_M_S2, 0.0, 0.0], dtype=np.float64)
            self.last_frame_count = -1
            self.packet_count = 0
            self.substep_history.clear()

    def _step_physics(self, pwm_cmds: tuple[int, ...], dt: float) -> None:
        # Motor commands 0..1 from ch 0..3 (1000..2000)
        cmd_norm = np.array(
            [np.clip((p - 1000.0) / 1000.0, 0.0, 1.0) for p in pwm_cmds[:4]],
            dtype=np.float64,
        )
        n_sub = max(1, int(np.ceil(dt / 0.002)))
        h = dt / n_sub

        for _ in range(n_sub):
            self.motor_norm += (h / self.tau_motor_s) * (cmd_norm - self.motor_norm)
            thrusts = self.max_thrust_per_motor_n * np.power(self.motor_norm, 1.5)

            R_ned_fw = quat_to_rotmat(self.q_ned_from_fw)
            R_fw_ned = R_ned_fw.T

            # Speed-dependent prop rolloff along nose +X_fw
            v_air_ned = self.vel_ned - self.wind_ned
            v_air_mag = float(np.linalg.norm(v_air_ned))
            if self.v_zero_thrust_m_s is not None and v_air_mag > 1.0:
                v_axial = max(0.0, float(np.dot(v_air_ned, R_ned_fw[:, 0])))
                rolloff = max(0.28, 1.0 - 0.72 * (v_axial / self.v_zero_thrust_m_s) ** 1.4)
                eff_thrusts = thrusts * rolloff
            else:
                eff_thrusts = thrusts

            # Quad-X Tailsitter moments in Forward-Flight FRD
            t1, t2, t3, t4 = eff_thrusts
            tau_x = self.k_roll_torque * ((t3 + t4) - (t1 + t2))
            tau_y = self.arm_z * ((t1 + t3) - (t2 + t4))
            tau_z = self.arm_y * ((t2 + t3) - (t1 + t4))
            tau_aero = -self.aero_rot_damp * (1.0 + 0.02 * v_air_mag) * self.omega_fw
            tau_total = np.array([tau_x, tau_y, tau_z], dtype=np.float64) + tau_aero

            # Euler rotational equations
            Iw = self.inertia_diag * self.omega_fw
            omega_dot = self.inertia_inv * (tau_total - np.cross(self.omega_fw, Iw))
            self.omega_fw = np.clip(self.omega_fw + omega_dot * h, -15.0, 15.0)
            self.q_ned_from_fw = quat_integrate_body_rates(
                self.q_ned_from_fw, self.omega_fw, h
            )

            # Linear forces in NED
            R_ned_fw = quat_to_rotmat(self.q_ned_from_fw)
            R_fw_ned = R_ned_fw.T
            total_thrust_n = float(np.sum(eff_thrusts))
            f_thrust_ned = R_ned_fw @ np.array([total_thrust_n, 0.0, 0.0], dtype=np.float64)

            alt_m = -float(self.pos_ned[2])
            rho = air_density_kg_m3(alt_m)
            if v_air_mag > 0.5:
                q_bar = 0.5 * rho * v_air_mag * v_air_mag
                v_air_fw = R_fw_ned @ v_air_ned
                f_drag_ned = -(q_bar * self.cd0_s / v_air_mag) * v_air_ned
                v_perp_fw = np.array([0.0, v_air_fw[1], v_air_fw[2]], dtype=np.float64)
                alpha_vec = v_perp_fw / max(v_air_mag, 1.0)
                alpha_n = float(np.linalg.norm(alpha_vec))
                if alpha_n > self.alpha_max_rad:
                    alpha_vec *= self.alpha_max_rad / alpha_n
                f_norm_fw = -q_bar * self.cn_alpha_s * alpha_vec
                f_norm_ned = R_ned_fw @ f_norm_fw
                fn_mag = float(np.linalg.norm(f_norm_fw))
                f_ind_mag = self.k_induced * (fn_mag * fn_mag) / max(q_bar * self.s_ref_m2, 1e-3)
                f_ind_ned = -(f_ind_mag / v_air_mag) * v_air_ned
                f_aero_ned = f_drag_ned + f_norm_ned + f_ind_ned
            else:
                f_aero_ned = np.zeros(3, dtype=np.float64)

            f_nongrav_ned = f_thrust_ned + f_aero_ned
            f_grav_ned = np.array([0.0, 0.0, self.mass_kg * GRAVITY_M_S2], dtype=np.float64)
            accel_ned = (f_nongrav_ned + f_grav_ned) / self.mass_kg
            self.vel_ned = self.vel_ned + accel_ned * h
            self.pos_ned = self.pos_ned + self.vel_ned * h

            # Launch pad ground constraint
            if self.pos_ned[2] >= 0.0:
                self.pos_ned[2] = 0.0
                if self.vel_ned[2] > 0.0:
                    self.vel_ned[2] = 0.0
                    # Pad friction keeps drone upright on tail before liftoff
                    if total_thrust_n < self.mass_kg * GRAVITY_M_S2 * 0.95:
                        self.vel_ned[:2] = 0.0
                        self.omega_fw[:] = 0.0
                        self.q_ned_from_fw = quat_from_axis_angle(
                            np.array([0.0, 1.0, 0.0]), np.radians(89.5)
                        )
                        f_nongrav_ned = np.array([0.0, 0.0, -self.mass_kg * GRAVITY_M_S2])

            self.specific_force_fw = R_fw_ned @ (f_nongrav_ned / self.mass_kg)
            self.time_s += h
            self.substep_history.append((self.time_s, self.pos_ned.copy()))

    def get_snapshot(self) -> JsonSitlSnapshot:
        with self._lock:
            return JsonSitlSnapshot(
                time_s=self.time_s,
                pos_ned=self.pos_ned.copy(),
                vel_ned=self.vel_ned.copy(),
                q_ned_from_fw=self.q_ned_from_fw.copy(),
                omega_fw=self.omega_fw.copy(),
                specific_force_fw=self.specific_force_fw.copy(),
                motor_norm=self.motor_norm.copy(),
            )

    def drain_substeps(self) -> list[tuple[float, np.ndarray]]:
        with self._lock:
            out = list(self.substep_history)
            self.substep_history.clear()
            return out

    def _serve_loop(self) -> None:
        assert self._sock is not None
        self._sock.settimeout(0.2)
        while not self._stop_event.is_set():
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break

            if len(data) < 40:
                continue
            magic, frame_rate, frame_count = struct.unpack("<HHI", data[:8])
            if magic == 18458 and len(data) >= 40:
                pwm = struct.unpack("<16H", data[8:40])
            elif magic == 29569 and len(data) >= 72:
                pwm = struct.unpack("<32H", data[8:72])
            else:
                continue

            with self._lock:
                self.packet_count += 1
                if frame_count != self.last_frame_count:
                    dt = 1.0 / max(1, frame_rate)
                    self._step_physics(pwm, dt)
                    self.last_frame_count = frame_count

                R_ned_fw = quat_to_rotmat(self.q_ned_from_fw)
                roll, pitch, yaw = rotmat_to_euler_zyx(R_ned_fw)
                payload = {
                    "timestamp": self.time_s,
                    "imu": {
                        "gyro": self.omega_fw.tolist(),
                        "accel_body": self.specific_force_fw.tolist(),
                    },
                    "position": self.pos_ned.tolist(),
                    "attitude": [roll, pitch, yaw],
                    "quaternion": self.q_ned_from_fw.tolist(),
                    "velocity": self.vel_ned.tolist(),
                }
            self._sock.sendto((json.dumps(payload) + "\n").encode("utf-8"), addr)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.listen_host, self.listen_port))
        self._thread = threading.Thread(target=self._serve_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


if __name__ == "__main__":
    srv = P1SunJsonSitlServer()
    srv.start()
    print("P1-SUN JSON SITL server listening on UDP 9002...")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        srv.stop()
