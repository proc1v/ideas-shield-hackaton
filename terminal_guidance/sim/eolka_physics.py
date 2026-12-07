"""6-DoF rigid-body and aerodynamic model for the 3 kg Eolka tailsitter."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from onboard.frames import (
    R_NOSE_FROM_COPTER,
    R_ned_from_nose,
    quat_integrate_body_rates,
    quat_normalize,
    quat_to_rotmat,
)

GRAVITY_M_S2 = 9.80665


def air_density_kg_m3(alt_m: float) -> float:
    """Standard exponential atmosphere density approximation up to 5 km."""
    alt_clamped = max(0.0, float(alt_m))
    return 1.225 * np.exp(-alt_clamped / 8500.0)


@dataclass
class EolkaParams:
    mass_kg: float = 3.0
    inertia_copter_diag: tuple[float, float, float] = (0.035, 0.035, 0.012)
    max_thrust_n: float = 115.0
    cd0_s: float = 0.0072
    cn_alpha_s: float = 0.16
    k_induced: float = 0.15
    alpha_max_rad: float = 0.35
    s_ref_m2: float = 0.08
    max_rate_rad_s: float = 6.0
    tau_rate_s: float = 0.035
    tau_thrust_s: float = 0.040
    v_zero_thrust_m_s: float | None = None
    gyro_noise_std_rad_s: float = 0.003
    accel_noise_std_m_s2: float = 0.08
    attitude_noise_std_rad: float = 0.002

    @classmethod
    def from_dict(cls, cfg: dict) -> "EolkaParams":
        return cls(
            mass_kg=float(cfg.get("mass_kg", 3.0)),
            inertia_copter_diag=tuple(cfg.get("inertia_copter_diag", (0.035, 0.035, 0.012))),
            max_thrust_n=float(cfg.get("max_thrust_n", 115.0)),
            cd0_s=float(cfg.get("cd0_s", 0.0072)),
            cn_alpha_s=float(cfg.get("cn_alpha_s", 0.16)),
            k_induced=float(cfg.get("k_induced", 0.15)),
            alpha_max_rad=float(cfg.get("alpha_max_rad", 0.35)),
            s_ref_m2=float(cfg.get("s_ref_m2", 0.08)),
            max_rate_rad_s=float(cfg.get("max_rate_rad_s", 6.0)),
            tau_rate_s=float(cfg.get("tau_rate_s", 0.035)),
            tau_thrust_s=float(cfg.get("tau_thrust_s", 0.040)),
            v_zero_thrust_m_s=(
                float(cfg["v_zero_thrust_m_s"])
                if cfg.get("v_zero_thrust_m_s") is not None
                else None
            ),
            gyro_noise_std_rad_s=float(cfg.get("gyro_noise_std_rad_s", 0.003)),
            accel_noise_std_m_s2=float(cfg.get("accel_noise_std_m_s2", 0.08)),
            attitude_noise_std_rad=float(cfg.get("attitude_noise_std_rad", 0.002)),
        )


@dataclass
class EolkaState:
    time_s: float = 0.0
    pos_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    q_ned_from_copter: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    )
    omega_copter: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    thrust_n: float = 0.0
    accel_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    specific_force_copter: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, -GRAVITY_M_S2], dtype=np.float64)
    )


class EolkaPhysics:
    """500 Hz sub-stepped 6-DoF rigid-body & cruciform aerodynamic simulator."""

    def __init__(
        self,
        params: EolkaParams | None = None,
        wind_ned: np.ndarray | None = None,
        seed: int = 0,
    ) -> None:
        self.params = params or EolkaParams()
        self.wind_ned = (
            np.asarray(wind_ned, dtype=np.float64)
            if wind_ned is not None
            else np.zeros(3, dtype=np.float64)
        )
        self.rng = np.random.default_rng(seed)
        self.state = EolkaState()
        self.dt_substep = 0.002  # 500 Hz physics

    def reset(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        omega_copter: np.ndarray | None = None,
        thrust_n: float = 0.0,
        time_s: float = 0.0,
    ) -> None:
        self.state = EolkaState(
            time_s=float(time_s),
            pos_ned=np.asarray(pos_ned, dtype=np.float64).copy(),
            vel_ned=np.asarray(vel_ned, dtype=np.float64).copy(),
            q_ned_from_copter=quat_normalize(q_ned_from_copter),
            omega_copter=(
                np.asarray(omega_copter, dtype=np.float64).copy()
                if omega_copter is not None
                else np.zeros(3, dtype=np.float64)
            ),
            thrust_n=float(thrust_n),
        )

    def _compute_forces_ned(
        self,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
        q_ned_from_copter: np.ndarray,
        thrust_n: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (total_force_ned, specific_force_ned_without_gravity)."""
        p = self.params
        R_n_ned = R_ned_from_nose(q_ned_from_copter)  # Nose -> NED
        R_ned_n = R_n_ned.T  # NED -> Nose

        # Thrust along Nose +X_n (-Z_c), with optional prop speed rolloff
        v_air_ned = vel_ned - self.wind_ned
        v_air_mag = float(np.linalg.norm(v_air_ned))
        eff_thrust_n = thrust_n
        if p.v_zero_thrust_m_s is not None and p.v_zero_thrust_m_s > 10.0:
            v_axial = max(0.0, float(np.dot(v_air_ned, R_n_ned[:, 0])))
            rolloff = max(0.22, 1.0 - 0.78 * (v_axial / p.v_zero_thrust_m_s) ** 1.4)
            eff_thrust_n = thrust_n * rolloff
        f_thrust_ned = R_n_ned @ np.array([eff_thrust_n, 0.0, 0.0], dtype=np.float64)

        # Aerodynamics in Nose FRD
        alt_m = -float(pos_ned[2])
        rho = air_density_kg_m3(alt_m)

        if v_air_mag > 0.5:
            q_bar = 0.5 * rho * v_air_mag * v_air_mag
            v_air_n = R_ned_n @ v_air_ned

            # Zero-lift axial drag opposite relative wind
            f_drag_ned = -(q_bar * p.cd0_s / v_air_mag) * v_air_ned

            # Normal force perpendicular to nose (+X_n)
            v_perp_n = np.array([0.0, v_air_n[1], v_air_n[2]], dtype=np.float64)
            alpha_vec = v_perp_n / max(v_air_mag, 1.0)
            alpha_norm = float(np.linalg.norm(alpha_vec))
            if alpha_norm > p.alpha_max_rad:
                alpha_vec = alpha_vec * (p.alpha_max_rad / alpha_norm)

            f_norm_n = -q_bar * p.cn_alpha_s * alpha_vec
            f_norm_ned = R_n_ned @ f_norm_n

            # Induced drag
            fn_mag = float(np.linalg.norm(f_norm_n))
            f_ind_mag = p.k_induced * (fn_mag * fn_mag) / max(q_bar * p.s_ref_m2, 1e-3)
            f_ind_ned = -(f_ind_mag / v_air_mag) * v_air_ned

            f_aero_ned = f_drag_ned + f_norm_ned + f_ind_ned
        else:
            f_aero_ned = np.zeros(3, dtype=np.float64)

        f_nongrav_ned = f_thrust_ned + f_aero_ned
        f_grav_ned = np.array([0.0, 0.0, p.mass_kg * GRAVITY_M_S2], dtype=np.float64)
        return f_nongrav_ned + f_grav_ned, f_nongrav_ned / p.mass_kg

    def step_rate_thrust(
        self,
        omega_cmd_copter: np.ndarray,
        thrust_cmd_n: float,
        dt: float,
    ) -> list[tuple[float, np.ndarray]]:
        """Advance physics by dt using 500 Hz sub-steps.

        Returns list of (time_s, pos_ned) at each sub-step for continuous CPA evaluation.
        """
        p = self.params
        omega_cmd = np.clip(
            np.asarray(omega_cmd_copter, dtype=np.float64),
            -p.max_rate_rad_s,
            p.max_rate_rad_s,
        )
        thrust_cmd = float(np.clip(thrust_cmd_n, 0.0, p.max_thrust_n))

        n_sub = max(1, int(np.ceil(dt / self.dt_substep)))
        h = dt / n_sub
        trajectory: list[tuple[float, np.ndarray]] = []

        s = self.state
        for _ in range(n_sub):
            # First-order actuator lags for body rates and motor thrust
            s.omega_copter = s.omega_copter + (h / p.tau_rate_s) * (
                omega_cmd - s.omega_copter
            )
            s.thrust_n = s.thrust_n + (h / p.tau_thrust_s) * (thrust_cmd - s.thrust_n)

            # Orientation integration
            s.q_ned_from_copter = quat_integrate_body_rates(
                s.q_ned_from_copter, s.omega_copter, h
            )

            # Translational forces & semi-implicit Euler integration
            f_total_ned, spec_force_ned = self._compute_forces_ned(
                s.pos_ned, s.vel_ned, s.q_ned_from_copter, s.thrust_n
            )
            s.accel_ned = f_total_ned / p.mass_kg
            s.vel_ned = s.vel_ned + s.accel_ned * h
            s.pos_ned = s.pos_ned + s.vel_ned * h

            # Prevent falling underground while still on launch pad
            if s.pos_ned[2] > 0.0:
                s.pos_ned[2] = 0.0
                if s.vel_ned[2] > 0.0:
                    s.vel_ned[2] = 0.0

            R_c_from_ned = quat_to_rotmat(s.q_ned_from_copter).T
            s.specific_force_copter = R_c_from_ned @ spec_force_ned
            s.time_s += h
            trajectory.append((s.time_s, s.pos_ned.copy()))

        return trajectory

    def sample_imu(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return noisy (q_ned_from_copter, gyro_copter, accel_copter)."""
        p = self.params
        s = self.state
        gyro = s.omega_copter + self.rng.normal(0.0, p.gyro_noise_std_rad_s, size=3)
        accel = s.specific_force_copter + self.rng.normal(
            0.0, p.accel_noise_std_m_s2, size=3
        )
        # Small attitude perturbation quaternion
        att_noise = self.rng.normal(0.0, p.attitude_noise_std_rad, size=3)
        dq = quat_integrate_body_rates(
            np.array([1.0, 0.0, 0.0, 0.0]), att_noise, 1.0
        )
        q_meas = quat_integrate_body_rates(s.q_ned_from_copter, att_noise, 1.0)
        _ = dq
        return q_meas, gyro, accel
