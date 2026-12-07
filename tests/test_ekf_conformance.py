"""Cross-stack EKF conformance: same measurement stream => same estimates.

Feeds one deterministic, noisy spherical measurement sequence to both
drone_simulation's ``RadarTracker`` (ENU) and terminal_guidance's
``SphericalKalmanFilter`` (ENU internally, NED boundary) and asserts the
posterior states and covariances match to floating-point tolerance.

This bypasses the two radar simulators (different RNG stream layouts by
design) and tests the actual claim: the port is the same filter.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from config import KalmanConfig, MeasurementErrorConfig
from estimation.kalman_filter import RadarTracker
from geometry.coordinates import cartesian_to_radar
from models.radar_measurement import RadarMeasurement, RadarObservation
from simulation.target_motion import simulate_turn_schedule

from onboard.radar_ekf import (
    SphericalKalmanFilter,
    SphericalMeasurement,
    SphericalRadarConfig,
)

SCENARIO = Path(__file__).resolve().parent.parent / "drone_simulation" / "scenarios" / "molniya_ekf_maneuver.yaml"

TOL = 1e-9

SIGMA_RANGE_M = 5.0
SIGMA_AZ_DEG = 0.3
SIGMA_EL_DEG = 0.3
SIGMA_RDOT_MPS = 0.5
PSD = 0.05
INITIAL_VEL_STD_MPS = 50.0

SCAN_PERIOD_S = 0.5
DURATION_S = 30.0
TRUTH_DT_S = 0.01


def _truth_samples_enu():
    from scenario_io import FRAME_ENU, load_scenario

    scn = load_scenario(SCENARIO)
    tgt = scn.target_list(FRAME_ENU)[0]
    traj = simulate_turn_schedule(
        np.asarray(tgt["initial_position_m"], dtype=np.float64),
        np.asarray(tgt["velocity_mps"], dtype=np.float64),
        DURATION_S,
        TRUTH_DT_S,
        tuple(tgt["turn_segments"]),
    )
    return traj, tgt


def _build_observations():
    """Deterministic noisy scan sequence (dropouts every 5th scan)."""
    traj, _ = _truth_samples_enu()
    rng = np.random.default_rng(7)

    observations = []
    scan_times = np.arange(SCAN_PERIOD_S, DURATION_S + 1e-9, SCAN_PERIOD_S)
    for i, t_scan in enumerate(scan_times):
        idx = int(round(t_scan / TRUTH_DT_S))
        pos = traj.states[idx, :3]
        vel = traj.states[idx, 3:]
        r, az_deg, el_deg, r_dot = cartesian_to_radar(pos, vel, np.zeros(3))

        measured = None
        if i % 5 != 3:  # deterministic missed scans
            measured = RadarMeasurement(
                timestamp=float(t_scan),
                range_m=float(r + rng.normal(0.0, SIGMA_RANGE_M)),
                azimuth_deg=float((az_deg + rng.normal(0.0, SIGMA_AZ_DEG)) % 360.0),
                elevation_deg=float(
                    np.clip(el_deg + rng.normal(0.0, SIGMA_EL_DEG), -89.9, 89.9)
                ),
                radial_velocity_mps=float(r_dot + rng.normal(0.0, SIGMA_RDOT_MPS)),
            )
        observations.append(
            RadarObservation(
                truth=RadarMeasurement(
                    timestamp=float(t_scan),
                    range_m=float(r),
                    azimuth_deg=float(az_deg),
                    elevation_deg=float(el_deg),
                    radial_velocity_mps=float(r_dot),
                ),
                measured=measured,
                in_range=True,
            )
        )
    return observations


def _run_drone_sim_tracker(observations, mode: str):
    tracker = RadarTracker(
        config=KalmanConfig(
            mode=mode,
            process_noise_psd=PSD,
            initial_velocity_std_mps=INITIAL_VEL_STD_MPS,
        ),
        radar_position=np.zeros(3),
        measurement_noise=MeasurementErrorConfig(
            range_m=SIGMA_RANGE_M,
            azimuth_deg=SIGMA_AZ_DEG,
            elevation_deg=SIGMA_EL_DEG,
            radial_velocity_mps=SIGMA_RDOT_MPS,
        ),
    )
    return tracker.run(observations)


def _run_terminal_guidance_filter(observations, mode: str):
    cfg = SphericalRadarConfig(
        radar_pos_ned=(0.0, 0.0, 0.0),  # ENU origin too: identical frame math
        ekf_mode=mode,
        process_noise_psd=PSD,
        initial_velocity_std_mps=INITIAL_VEL_STD_MPS,
        sigma_range_m=SIGMA_RANGE_M,
        sigma_az_deg=SIGMA_AZ_DEG,
        sigma_el_deg=SIGMA_EL_DEG,
        sigma_rdot_mps=SIGMA_RDOT_MPS,
    )
    kf = SphericalKalmanFilter(cfg)

    states, covs = [], []
    t_prev = None
    for obs in observations:
        t = obs.timestamp
        meas = obs.measured
        if not kf.initialized:
            if meas is None:
                continue
            kf.update(_spherical(meas))
        else:
            kf.predict(t - t_prev)
            if meas is not None:
                kf.update(_spherical(meas))
        t_prev = t
        states.append(kf.x.copy())
        covs.append(kf.P.copy())
    return np.asarray(states), np.asarray(covs)


def _spherical(meas: RadarMeasurement) -> SphericalMeasurement:
    return SphericalMeasurement(
        timestamp_s=meas.timestamp,
        r_m=meas.range_m,
        az_deg=meas.azimuth_deg,
        el_deg=meas.elevation_deg,
        r_dot_mps=meas.radial_velocity_mps,
    )


@pytest.mark.parametrize("mode", ["ekf", "converted"])
def test_ekf_matches_drone_simulation_tracker(mode):
    observations = _build_observations()
    assert sum(o.detected for o in observations) >= 20  # enough updates to converge

    history = _run_drone_sim_tracker(observations, mode)
    states_tg, covs_tg = _run_terminal_guidance_filter(observations, mode)

    assert history.states.shape == states_tg.shape
    np.testing.assert_allclose(states_tg, history.states, atol=TOL, rtol=0.0)
    np.testing.assert_allclose(covs_tg, history.covariances, atol=TOL, rtol=0.0)


def test_converges_to_truth():
    """Sanity: the shared filter setup actually converges on this scenario."""
    observations = _build_observations()
    history = _run_drone_sim_tracker(observations, "ekf")
    final_err = np.linalg.norm(history.states[-1, :3] - _final_truth_pos_enu())
    assert final_err < 15.0  # sigma_range = 5 m; converged estimates are well within


def _final_truth_pos_enu() -> np.ndarray:
    traj, _ = _truth_samples_enu()
    return traj.states[-1, :3]
