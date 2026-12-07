"""Constant-velocity Kalman filtering of radar measurements.

Model
-----
State ``x = [x, y, z, vx, vy, vz]`` (ENU, SI). Discrete dynamics::

    x[k+1] = F(dt) x[k] + w[k],   w ~ N(0, Q(dt))

``Q`` is the discretised *continuous white-noise acceleration* (CWNA) model
with power spectral density ``q`` [m²/s³], per axis::

    Q_axis = q * [[dt³/3, dt²/2],
                  [dt²/2, dt   ]]

Two measurement options are provided by :class:`RadarTracker`:

* ``"converted"`` - each (r, az, el) detection is converted to an ENU
  position; ``z = H x + v`` with ``H = [I 0]`` and a per-measurement
  covariance ``R = J Σ Jᵀ`` from first-order propagation of the spherical
  noise ``Σ = diag(σr², σaz², σel²)``. Linear KF; radial velocity unused.
* ``"ekf"`` - Extended KF using ``z = h(x) + v`` with
  ``h = (r, az, el, r_dot)`` and its Jacobian. Uses radial velocity.

Assumptions and limitations
---------------------------
* The target truly moves with (nearly) constant velocity; manoeuvres are
  only absorbed through ``Q``. A large manoeuvre with small ``q`` lags.
* Radar noise is zero-mean, white, Gaussian and independent across
  channels. **Biases are not estimated**: a non-zero radar bias produces
  a systematic track error the filter cannot detect.
* Both modes linearise a nonlinear sensor. At long range with large
  angular noise the converted-measurement covariance and the EKF become
  inconsistent (the "banana" shaped true uncertainty); no debiasing of
  the converted measurements is done.
* Azimuth is singular directly above the radar (horizontal range → 0);
  the Jacobian is regularised but accuracy degrades there.
* Single target, perfect data association, no clutter/false alarms.
* Track is initialised from the first detection with zero velocity and a
  large velocity variance; early estimates are therefore transient.
* The radar is assumed stationary.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from config import KalmanConfig, MeasurementErrorConfig
from geometry.coordinates import (
    radar_measurement_function,
    radar_measurement_jacobian,
    radar_to_cartesian,
    spherical_to_enu_jacobian,
    wrap_angle_rad_pi,
)
from models.radar_measurement import RadarObservation
from models.state import STATE_DIM, cv_transition_matrix

FloatArray = NDArray[np.float64]


def cwna_process_noise(dt: float, psd: float) -> FloatArray:
    """Discrete process-noise covariance for the CWNA model (6x6)."""
    q11 = dt**3 / 3.0
    q12 = dt**2 / 2.0
    q22 = dt
    Q = np.zeros((STATE_DIM, STATE_DIM))
    for i in range(3):
        Q[i, i] = q11
        Q[i, i + 3] = Q[i + 3, i] = q12
        Q[i + 3, i + 3] = q22
    return psd * Q


class KalmanFilter:
    """Generic (extended) Kalman filter with a constant-velocity model.

    Args:
        x0: Initial state ``(6,)``.
        P0: Initial covariance ``(6, 6)``.
        process_noise_psd: CWNA spectral density q [m²/s³].
    """

    def __init__(self, x0: ArrayLike, P0: ArrayLike, process_noise_psd: float) -> None:
        self.x = np.asarray(x0, dtype=float).reshape(STATE_DIM).copy()
        self.P = np.asarray(P0, dtype=float).reshape(STATE_DIM, STATE_DIM).copy()
        self.q = float(process_noise_psd)

    def predict(self, dt: float) -> None:
        """Propagate state and covariance forward by ``dt`` seconds."""
        if dt < 0:
            raise ValueError("dt must be non-negative")
        if dt == 0:
            return
        F = cv_transition_matrix(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + cwna_process_noise(dt, self.q)

    def update(
        self,
        z: ArrayLike,
        H: ArrayLike,
        R: ArrayLike,
        predicted_measurement: ArrayLike | None = None,
        residual_fn: Callable[[FloatArray, FloatArray], FloatArray] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Measurement update (Joseph form).

        Args:
            z: Measurement vector ``(m,)``.
            H: Measurement matrix / Jacobian ``(m, 6)``.
            R: Measurement noise covariance ``(m, m)``.
            predicted_measurement: ``h(x)`` for an EKF update; defaults to
                ``H x`` (linear KF).
            residual_fn: ``f(z, z_pred) -> innovation``, e.g. to wrap angles.
                Defaults to plain subtraction.

        Returns:
            ``(innovation, innovation_covariance)``.
        """
        z = np.asarray(z, dtype=float)
        H = np.asarray(H, dtype=float)
        R = np.asarray(R, dtype=float)
        z_pred = H @ self.x if predicted_measurement is None else np.asarray(predicted_measurement, float)
        y = residual_fn(z, z_pred) if residual_fn else z - z_pred

        S = H @ self.P @ H.T + R
        K = np.linalg.solve(S.T, (self.P @ H.T).T).T  # P Hᵀ S⁻¹
        self.x = self.x + K @ y
        I_KH = np.eye(STATE_DIM) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)
        return y, S


@dataclass
class TrackHistory:
    """Filter output at every radar scan after track initialisation.

    Attributes:
        times: Scan timestamps ``(N,)`` [s].
        states: Posterior (or prediction-only, if missed) states ``(N, 6)``.
        covariances: Corresponding covariances ``(N, 6, 6)``.
        updated: True where a detection was used, False for coast-only scans.
        nis: Normalised innovation squared (NaN when not updated).
    """

    times: FloatArray
    states: FloatArray
    covariances: FloatArray
    updated: NDArray[np.bool_]
    nis: FloatArray

    @property
    def positions(self) -> FloatArray:
        return self.states[:, :3]

    @property
    def velocities(self) -> FloatArray:
        return self.states[:, 3:]


class RadarTracker:
    """Runs a :class:`KalmanFilter` over a sequence of radar observations.

    Args:
        config: Filter settings.
        radar_position: Radar ENU position ``(3,)``.
        measurement_noise: Radar noise the filter assumes (1-sigma).
    """

    def __init__(
        self,
        config: KalmanConfig,
        radar_position: ArrayLike,
        measurement_noise: MeasurementErrorConfig,
    ) -> None:
        if config.mode not in ("converted", "ekf"):
            raise ValueError(f"unknown filter mode {config.mode!r}")
        self.config = config
        self.radar_position = np.asarray(radar_position, dtype=float)
        n = measurement_noise
        self._sph_var = np.array(
            [n.range_m**2, np.radians(n.azimuth_deg) ** 2, np.radians(n.elevation_deg) ** 2]
        )
        self._rdot_var = n.radial_velocity_mps**2
        self.kf: KalmanFilter | None = None

    def converted_measurement(self, r: float, az_deg: float, el_deg: float) -> tuple[FloatArray, FloatArray]:
        """ENU position and its 3x3 covariance from a spherical measurement."""
        pos = radar_to_cartesian(r, az_deg, el_deg, self.radar_position)
        J = spherical_to_enu_jacobian(r, np.radians(az_deg), np.radians(el_deg))
        return pos, J @ np.diag(self._sph_var) @ J.T

    def initialise(self, meas: FloatArray) -> KalmanFilter:
        """Initialise a track from the first detection.

        Converted position with its measurement covariance. The velocity
        starts at the measured radial velocity along the line of sight
        (tangential component unknown -> zero) with a large variance, so
        the very next gated update already sees a sane rdot prediction.
        """
        pos, R_pos = self.converted_measurement(meas[0], meas[1], meas[2])
        los = pos - self.radar_position
        los_hat = los / max(np.linalg.norm(los), 1e-9)
        v_init = meas[3] * los_hat  # radial component only (meas[3] = rdot, positive receding)
        P0 = np.zeros((STATE_DIM, STATE_DIM))
        P0[:3, :3] = R_pos + 1e-6 * np.eye(3)
        P0[3:, 3:] = self.config.initial_velocity_std_mps**2 * np.eye(3)
        return KalmanFilter(np.concatenate([pos, v_init]), P0, self.config.process_noise_psd)

    def innovation(self, kf: KalmanFilter, meas: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Innovation ``y`` and covariance ``S`` for a candidate measurement.

        Computes the predicted measurement (and its Jacobian in EKF mode)
        **without changing the filter** — the building block for gating
        and data association.
        """
        r, az_deg, el_deg, rdot = meas
        if self.config.mode == "converted":
            z, R = self.converted_measurement(r, az_deg, el_deg)
            H = np.hstack([np.eye(3), np.zeros((3, 3))])
            y = z - H @ kf.x
            S = H @ kf.P @ H.T + R
            return y, S
        z = np.array([r, np.radians(az_deg), np.radians(el_deg), rdot])
        H = radar_measurement_jacobian(kf.x, self.radar_position)
        R = np.diag([*self._sph_var, self._rdot_var])
        z_pred = radar_measurement_function(kf.x, self.radar_position)
        y = z - z_pred
        y[1] = wrap_angle_rad_pi(y[1])
        S = H @ kf.P @ H.T + R
        return y, S

    def update(self, kf: KalmanFilter, meas: FloatArray) -> float:
        """Apply one measurement update (Joseph form); return the NIS."""
        r, az_deg, el_deg, rdot = meas
        if self.config.mode == "converted":
            z, R = self.converted_measurement(r, az_deg, el_deg)
            H = np.hstack([np.eye(3), np.zeros((3, 3))])
            y = z - H @ kf.x
        else:
            z = np.array([r, np.radians(az_deg), np.radians(el_deg), rdot])
            H = radar_measurement_jacobian(kf.x, self.radar_position)
            R = np.diag([*self._sph_var, self._rdot_var])
            z_pred = radar_measurement_function(kf.x, self.radar_position)
            y = z - z_pred
            y[1] = wrap_angle_rad_pi(y[1])
        S = H @ kf.P @ H.T + R
        K = np.linalg.solve(S.T, (kf.P @ H.T).T).T  # P Hᵀ S⁻¹
        kf.x = kf.x + K @ y
        I_KH = np.eye(STATE_DIM) - K @ H
        kf.P = I_KH @ kf.P @ I_KH.T + K @ R @ K.T
        kf.P = 0.5 * (kf.P + kf.P.T)
        return float(y @ np.linalg.solve(S, y))

    def run(self, observations: list[RadarObservation]) -> TrackHistory:
        """Filter all observations in time order.

        Scans before the first detection produce no output. After
        initialisation, missed scans are coasted (prediction only).
        """
        times, states, covs, updated, nis = [], [], [], [], []
        kf: KalmanFilter | None = None
        t_prev = 0.0
        for obs in sorted(observations, key=lambda o: o.timestamp):
            t = obs.timestamp
            if kf is None:
                if not obs.detected:
                    continue
                kf = self.initialise(obs.measured.as_array())  # type: ignore[union-arg...
                did_update, nis_k = True, np.nan
            else:
                kf.predict(t - t_prev)
                if obs.detected:
                    nis_k = self.update(kf, obs.measured.as_array())  # type: ignore[union-attr]
                    did_update = True
                else:
                    did_update, nis_k = False, np.nan
            t_prev = t
            times.append(t)
            states.append(kf.x.copy())
            covs.append(kf.P.copy())
            updated.append(did_update)
            nis.append(nis_k)

        self.kf = kf
        return TrackHistory(
            times=np.array(times, dtype=float),
            states=np.array(states, dtype=float).reshape(-1, STATE_DIM),
            covariances=np.array(covs, dtype=float).reshape(-1, STATE_DIM, STATE_DIM),
            updated=np.array(updated, dtype=bool),
            nis=np.array(nis, dtype=float),
        )
