"""3D Proportional Navigation (with FOV-constrained bias) and Tailsitter controller."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from onboard.frames import (
    FirmwareMode,
    R_ned_from_nose_mode,
    nose_rates_to_mav_rates,
    quat_from_axis_angle,
    quat_from_nose_dir_for_mode,
    quat_to_rotmat,
    rotmat_to_quat,
)

GRAVITY_M_S2 = 9.80665
G_NED = np.array([0.0, 0.0, GRAVITY_M_S2], dtype=np.float64)


@dataclass(frozen=True)
class GuidanceCommand:
    body_roll_rate: float
    body_pitch_rate: float
    body_yaw_rate: float
    thrust_norm: float
    a_cmd_ned: np.ndarray
    target_quat_ned_from_body: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )


def compute_pn_accel(
    vel_m_ned: np.ndarray,
    los_ned: np.ndarray,
    omega_los_ned: np.ndarray,
    nav_gain: float = 4.0,
    vc_m_s: float | None = None,
    max_lat_accel_g: float = 6.5,
    max_off_boresight_deg: float = 0.0,
    fov_bias_gain: float = 1.5,
    nose_dir_ned: np.ndarray | None = None,
    include_gravity_comp: bool = True,
    use_nose_for_fov: bool = False,
) -> np.ndarray:
    """Compute 3D PN lateral acceleration + FOV-keeping bias + gravity compensation.

    When velocity-to-LOS lead angle exceeds max_off_boresight_deg - 3.2 deg (~21.8 deg),
    adds a smooth lateral pull toward los_ned so the target stays inside the
    22.9 deg InfiRay 640 9.1mm half-HFOV even on 310 km/h vs 200 km/h crossing intercepts.
    """
    r_hat = np.asarray(los_ned, dtype=np.float64)
    r_hat = r_hat / max(float(np.linalg.norm(r_hat)), 1e-9)
    omega = np.asarray(omega_los_ned, dtype=np.float64)
    vel = np.asarray(vel_m_ned, dtype=np.float64)

    if vc_m_s is not None and vc_m_s > 10.0:
        a_pn = float(nav_gain) * float(vc_m_s) * np.cross(omega, r_hat)
    else:
        a_pn = float(nav_gain) * np.cross(omega, vel)

    v_mag = float(np.linalg.norm(vel))
    axis_ref = vel / v_mag if v_mag > 5.0 else r_hat
    g_perp = G_NED - np.dot(G_NED, axis_ref) * axis_ref

    a_fov = np.zeros(3, dtype=np.float64)
    if v_mag > 15.0 and max_off_boresight_deg > 0.0:
        if use_nose_for_fov and nose_dir_ned is not None:
            n_arr = np.asarray(nose_dir_ned, dtype=np.float64)
            fov_axis = n_arr / max(float(np.linalg.norm(n_arr)), 1e-9)
        else:
            fov_axis = axis_ref
        eps = float(np.arccos(np.clip(np.dot(fov_axis, r_hat), -1.0, 1.0)))
        eps_max = np.radians(max_off_boresight_deg)
        eps_soft = np.radians(max(0.0, max_off_boresight_deg - 4.5))
        fov_weight = float(np.clip(1.0 - float(np.linalg.norm(omega)) / 0.20, 0.0, 1.0))
        if eps > eps_soft and eps < np.radians(45.0) and fov_weight > 0.0:
            r_perp = r_hat - np.dot(r_hat, fov_axis) * fov_axis
            rp_n = float(np.linalg.norm(r_perp))
            if rp_n > 1e-6:
                r_perp /= rp_n
                excess = float(np.clip((eps - eps_soft) / max(eps_max - eps_soft, 1e-3), 0.0, 1.5))
                a_fov = v_mag * float(fov_bias_gain) * fov_weight * excess * r_perp
                a_fov_cap = 3.0 * GRAVITY_M_S2
                a_fov_mag = float(np.linalg.norm(a_fov))
                if a_fov_mag > a_fov_cap:
                    a_fov = a_fov * (a_fov_cap / a_fov_mag)

    a_total = a_pn + a_fov - g_perp if include_gravity_comp else (a_pn + a_fov)

    a_max = float(max_lat_accel_g) * GRAVITY_M_S2
    a_norm = float(np.linalg.norm(a_total))
    if a_norm > a_max:
        a_total = a_total * (a_max / a_norm)
    return a_total


class TailsitterController:
    """Maps desired NED flight direction / lateral acceleration to ArduCopter or ArduPlane commands."""

    def __init__(
        self,
        mass_kg: float = 3.0,
        max_thrust_n: float = 115.0,
        cn_alpha_s: float = 0.16,
        cd0_s: float = 0.0072,
        kp_att: float = 4.5,
        kp_roll: float = 3.0,
        max_rate_rad_s: float = 6.0,
        firmware_mode: FirmwareMode = "arducopter_90deg",
    ) -> None:
        self.mass_kg = float(mass_kg)
        self.max_thrust_n = float(max_thrust_n)
        self.cn_alpha_s = float(cn_alpha_s)
        self.cd0_s = float(cd0_s)
        self.kp_att = float(kp_att)
        self.kp_roll = float(kp_roll)
        self.max_rate_rad_s = float(max_rate_rad_s)
        self.firmware_mode: FirmwareMode = firmware_mode
        self._speed_err_int = 0.0

    def reset(self) -> None:
        self._speed_err_int = 0.0

    def speed_hold_thrust(
        self,
        vel_ned: np.ndarray,
        alt_m: float,
        target_speed_m_s: float,
        dt: float,
        min_thrust: float = 0.15,
        max_thrust: float = 1.0,
    ) -> float:
        """Feed-forward drag balance + PI speed hold for 300-500 km/h cruise/dash."""
        speed = float(np.linalg.norm(vel_ned))
        rho = 1.225 * np.exp(-max(0.0, alt_m) / 8500.0)
        q_bar_tgt = 0.5 * rho * target_speed_m_s * target_speed_m_s
        sin_climb = -float(vel_ned[2]) / max(speed, 1.0)
        t_ff = q_bar_tgt * self.cd0_s + self.mass_kg * GRAVITY_M_S2 * sin_climb

        err = target_speed_m_s - speed
        self._speed_err_int = float(np.clip(self._speed_err_int + err * dt, -30.0, 30.0))
        t_cmd_n = t_ff + 2.2 * err + 0.35 * self._speed_err_int
        return float(np.clip(t_cmd_n / self.max_thrust_n, min_thrust, max_thrust))

    def direction_to_copter_cmd(
        self,
        d_des_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        thrust_norm: float,
        a_ff_ned: np.ndarray | None = None,
        vel_mag: float = 0.0,
        stabilize_roll: bool = True,
    ) -> GuidanceCommand:
        """Point Nose +X_n toward d_des_ned using quaternion error -> MAVLink body rates + target quat."""
        d_des = np.asarray(d_des_ned, dtype=np.float64)
        dn = float(np.linalg.norm(d_des))
        if dn < 1e-9:
            d_des = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            d_des /= dn

        R_n_ned = R_ned_from_nose_mode(q_ned_from_copter, self.firmware_mode)
        R_ned_n = R_n_ned.T
        d_n = R_ned_n @ d_des

        e_yaw = float(np.arctan2(d_n[1], d_n[0]))
        e_pitch = float(np.arctan2(-d_n[2], np.hypot(d_n[0], d_n[1])))

        q_ff, r_ff = 0.0, 0.0
        if a_ff_ned is not None and vel_mag > 15.0:
            a_n = R_ned_n @ np.asarray(a_ff_ned, dtype=np.float64)
            r_ff = float(a_n[1] / vel_mag)
            q_ff = float(-a_n[2] / vel_mag)

        x_nose_ned = R_n_ned[:, 0]
        p_n = 0.0
        if stabilize_roll and abs(float(x_nose_ned[2])) < 0.85:
            y_nose_ned = R_n_ned[:, 1]
            z_nose_ned = R_n_ned[:, 2]
            phi_roll = float(np.arctan2(y_nose_ned[2], z_nose_ned[2]))
            p_n = -self.kp_roll * phi_roll

        q_n = self.kp_att * e_pitch + q_ff
        r_n = self.kp_att * e_yaw + r_ff

        p_m, q_m, r_m = nose_rates_to_mav_rates(
            p_n, q_n, r_n, firmware_mode=self.firmware_mode
        )
        rates_m = np.clip(
            np.array([p_m, q_m, r_m], dtype=np.float64),
            -self.max_rate_rad_s,
            self.max_rate_rad_s,
        )
        q_target = quat_from_nose_dir_for_mode(d_des, firmware_mode=self.firmware_mode)
        return GuidanceCommand(
            body_roll_rate=float(rates_m[0]),
            body_pitch_rate=float(rates_m[1]),
            body_yaw_rate=float(rates_m[2]),
            thrust_norm=float(np.clip(thrust_norm, 0.0, 1.0)),
            a_cmd_ned=a_ff_ned.copy() if a_ff_ned is not None else np.zeros(3),
            target_quat_ned_from_body=q_target,
        )

    def accel_to_copter_cmd(
        self,
        a_lat_cmd_ned: np.ndarray,
        vel_ned: np.ndarray,
        alt_m: float,
        q_ned_from_copter: np.ndarray,
        thrust_norm: float,
        los_fallback_ned: np.ndarray | None = None,
    ) -> GuidanceCommand:
        """Convert desired lateral acceleration a_lat_cmd_ned into Nose vector -> MAVLink rates."""
        vel = np.asarray(vel_ned, dtype=np.float64)
        speed = float(np.linalg.norm(vel))
        if speed > 5.0:
            v_hat = vel / speed
        elif los_fallback_ned is not None:
            v_hat = los_fallback_ned / max(float(np.linalg.norm(los_fallback_ned)), 1e-9)
        else:
            v_hat = R_ned_from_nose_mode(q_ned_from_copter, self.firmware_mode)[:, 0]

        rho = 1.225 * np.exp(-max(0.0, alt_m) / 8500.0)
        q_bar = 0.5 * rho * speed * speed
        thrust_n = float(np.clip(thrust_norm, 0.0, 1.0)) * self.max_thrust_n
        k_a = max((thrust_n + q_bar * self.cn_alpha_s) / self.mass_kg, 15.0)

        a_perp = a_lat_cmd_ned - np.dot(a_lat_cmd_ned, v_hat) * v_hat
        d_des_ned = v_hat + a_perp / k_a
        cmd = self.direction_to_copter_cmd(
            d_des_ned=d_des_ned,
            q_ned_from_copter=q_ned_from_copter,
            thrust_norm=thrust_norm,
            a_ff_ned=a_perp,
            vel_mag=speed,
            stabilize_roll=True,
        )
        if self.firmware_mode == "arduplane_tailsitter":
            q_btt = btt_quat_from_accel_ned(
                a_lat_cmd_ned=a_lat_cmd_ned,
                vel_ned=vel,
                d_des_ned=d_des_ned,
            )
            return GuidanceCommand(
                body_roll_rate=cmd.body_roll_rate,
                body_pitch_rate=cmd.body_pitch_rate,
                body_yaw_rate=cmd.body_yaw_rate,
                thrust_norm=cmd.thrust_norm,
                a_cmd_ned=cmd.a_cmd_ned,
                target_quat_ned_from_body=q_btt,
            )
        return cmd

    def direct_pn_rates_cmd(
        self,
        a_pn_fov_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        speed_m_s: float,
        thrust_norm: float,
        pitch_rate_scale: float = 2.2,
        yaw_rate_scale: float = 3.0,
    ) -> GuidanceCommand:
        """GPS-delay-free direct strapdown rate PN projected into instantaneous IMU frame."""
        R_n_ned = R_ned_from_nose_mode(q_ned_from_copter, self.firmware_mode)
        a_n = R_n_ned.T @ np.asarray(a_pn_fov_ned, dtype=np.float64)
        v_ref = max(float(speed_m_s), 30.0)
        q_n = float(pitch_rate_scale) * (-float(a_n[2]) / v_ref)
        r_n = float(yaw_rate_scale) * (float(a_n[1]) / v_ref)
        p_n = (
            -self.kp_roll * float(np.arctan2(R_n_ned[2, 1], R_n_ned[2, 2]))
            if abs(float(R_n_ned[2, 0])) < 0.85
            else 0.0
        )
        p_m, q_m, r_m = nose_rates_to_mav_rates(
            p_n, q_n, r_n, firmware_mode=self.firmware_mode
        )
        rates_m = np.clip(
            np.array([p_m, q_m, r_m], dtype=np.float64),
            -self.max_rate_rad_s,
            self.max_rate_rad_s,
        )
        return GuidanceCommand(
            body_roll_rate=float(rates_m[0]),
            body_pitch_rate=float(rates_m[1]),
            body_yaw_rate=float(rates_m[2]),
            thrust_norm=float(np.clip(thrust_norm, 0.0, 1.0)),
            a_cmd_ned=np.asarray(a_pn_fov_ned, dtype=np.float64).copy(),
        )


def btt_quat_from_accel_ned(
    a_lat_cmd_ned: np.ndarray,
    vel_ned: np.ndarray,
    d_des_ned: np.ndarray,
    max_bank_deg: float = 72.0,
    max_pitch_deg: float = 68.0,
) -> np.ndarray:
    """Build coordinated Bank-to-Turn (roll+pitch+yaw) quaternion for ArduPlane GUIDED."""
    vel = np.asarray(vel_ned, dtype=np.float64)
    speed = float(np.linalg.norm(vel))
    v_hat = vel / speed if speed > 5.0 else d_des_ned / max(float(np.linalg.norm(d_des_ned)), 1e-9)
    g_perp = G_NED - np.dot(G_NED, v_hat) * v_hat
    a_pn = np.asarray(a_lat_cmd_ned, dtype=np.float64) + g_perp

    horiz_spd = float(np.hypot(vel[0], vel[1]))
    if horiz_spd > 5.0:
        hdg = float(np.arctan2(vel[1], vel[0]))
    else:
        hdg = float(np.arctan2(d_des_ned[1], d_des_ned[0]))

    right_h = np.array([-np.sin(hdg), np.cos(hdg), 0.0], dtype=np.float64)
    a_right = float(np.dot(a_pn, right_h))
    a_up = float(-a_pn[2])

    bank_lim = np.radians(max_bank_deg)
    bank = float(
        np.clip(
            np.arctan2(1.4 * a_right, max(4.0, GRAVITY_M_S2 + a_up)),
            -bank_lim,
            bank_lim,
        )
    )

    d_norm = d_des_ned / max(float(np.linalg.norm(d_des_ned)), 1e-9)
    gamma_vel = float(np.arcsin(np.clip(-v_hat[2], -0.95, 0.95))) if speed > 15.0 else float(np.arcsin(np.clip(-d_norm[2], -0.95, 0.95)))
    pitch_lim = np.radians(max_pitch_deg)
    pitch_lead = float(np.clip(0.014 * a_up, -0.32, 0.32))
    pitch = float(
        np.clip(
            gamma_vel + pitch_lead + 0.05 * (1.0 - np.cos(bank)),
            -pitch_lim,
            pitch_lim,
        )
    )
    hdg_cmd = hdg + float(np.clip(0.03 * a_right, -0.45, 0.45))

    Rz = quat_to_rotmat(quat_from_axis_angle(np.array([0.0, 0.0, 1.0]), hdg_cmd))
    Ry = quat_to_rotmat(quat_from_axis_angle(np.array([0.0, 1.0, 0.0]), pitch))
    Rx = quat_to_rotmat(quat_from_axis_angle(np.array([1.0, 0.0, 0.0]), bank))
    return rotmat_to_quat(Rz @ Ry @ Rx)
