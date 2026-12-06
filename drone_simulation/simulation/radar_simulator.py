"""Virtual radar producing (range, azimuth, elevation, radial velocity).

Error model per channel ``c``::

    measured_c = truth_c + bias_c + noise_c,   noise_c ~ N(0, sigma_c²)

* ``bias`` models (in)accuracy - a constant calibration offset.
* ``noise`` models precision - independent per scan and channel.
* A target beyond ``max_range_m`` is never detected; within range it is
  detected with probability ``detection_probability`` (Bernoulli per scan).

Determinism: all random numbers for a run are drawn up front from the
supplied :class:`numpy.random.Generator` in a fixed order, so a given seed
always reproduces the same detections.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from config import RadarConfig
from geometry.coordinates import cartesian_to_radar, wrap_angle_deg
from models.radar_measurement import MergedScan, RadarMeasurement, RadarObservation
from models.state import Trajectory


class RadarSimulator:
    """Stationary radar sampling a ground-truth trajectory.

    Args:
        config: Radar parameters (position, rate, range, noise, bias, Pd).
        rng: Random generator; pass ``np.random.default_rng(seed)`` for
            reproducible runs.
    """

    def __init__(self, config: RadarConfig, rng: np.random.Generator) -> None:
        if config.update_rate_hz <= 0:
            raise ValueError("update_rate_hz must be positive")
        if not 0.0 <= config.detection_probability <= 1.0:
            raise ValueError("detection_probability must be in [0, 1]")
        self.config = config
        self.rng = rng
        self.position = np.asarray(config.position_m, dtype=float)
        n, b = config.noise, config.bias
        self._sigma = np.array([n.range_m, n.azimuth_deg, n.elevation_deg, n.radial_velocity_mps])
        self._bias = np.array([b.range_m, b.azimuth_deg, b.elevation_deg, b.radial_velocity_mps])

    def scan_times(self, trajectory: Trajectory) -> np.ndarray:
        """Scan instants ``t0 + k/f`` falling within the trajectory span."""
        t0, t1 = float(trajectory.times[0]), float(trajectory.times[-1])
        period = 1.0 / self.config.update_rate_hz
        n = int(np.floor((t1 - t0) / period + 1e-9)) + 1
        return t0 + period * np.arange(n)

    def ideal_measurements(self, times: np.ndarray, trajectory: Trajectory) -> np.ndarray:
        """Noise-free measurements ``(N, 4)``: range, az_deg, el_deg, r_dot."""
        states = trajectory.interpolate(times)
        rng, az, el, rdot = cartesian_to_radar(states[:, :3], states[:, 3:], self.position)
        return np.column_stack([rng, az, el, rdot])

    def simulate(self, trajectory: Trajectory) -> list[RadarObservation]:
        """Generate one observation per scan.

        Returns:
            List of :class:`RadarObservation` holding both the ground-truth
            and the noisy measurement (``None`` when missed).
        """
        times = self.scan_times(trajectory)
        truth = self.ideal_measurements(times, trajectory)
        n = len(times)

        # Fixed draw order -> reproducible for a given seed.
        noise = self.rng.standard_normal((n, 4)) * self._sigma
        detect_draw = self.rng.random(n)

        noisy = truth + self._bias + noise
        noisy[:, 0] = np.maximum(noisy[:, 0], 0.0)
        noisy[:, 1] = wrap_angle_deg(noisy[:, 1])
        noisy[:, 2] = np.clip(noisy[:, 2], -90.0, 90.0)

        in_range = truth[:, 0] <= self.config.max_range_m
        detected = in_range & (detect_draw < self.config.detection_probability)

        observations: list[RadarObservation] = []
        for i, t in enumerate(times):
            true_m = RadarMeasurement(float(t), *map(float, truth[i]))
            meas = RadarMeasurement(float(t), *map(float, noisy[i])) if detected[i] else None
            observations.append(RadarObservation(truth=true_m, measured=meas, in_range=bool(in_range[i])))
        return observations

    def simulate_multi(self, truths: Sequence[Trajectory]) -> list[MergedScan]:
        """Scan all targets and merge detections into one unlabelled stream.

        Each scan time produces 0..N detections — one per detected target.
        Determinism: target 0 draws its noise and detection draws for all
        scans first, then target 1, and so on.

        Args:
            truths: Ground-truth trajectories sharing the same time span.

        Returns:
            One :class:`MergedScan` per scan time.
        """
        if not truths:
            raise ValueError("at least one target trajectory is required")
        times = self.scan_times(truths[0])
        n = len(times)
        per_scan: list[list[RadarMeasurement]] = [[] for _ in range(n)]
        per_scan_labels: list[list[int]] = [[] for _ in range(n)]
        for i, truth in enumerate(truths):
            ideal = self.ideal_measurements(times, truth)
            noise = self.rng.standard_normal((n, 4)) * self._sigma
            detect_draw = self.rng.random(n)
            noisy = ideal + self._bias + noise
            noisy[:, 0] = np.maximum(noisy[:, 0], 0.0)
            noisy[:, 1] = wrap_angle_deg(noisy[:, 1])
            noisy[:, 2] = np.clip(noisy[:, 2], -90.0, 90.0)
            in_range = ideal[:, 0] <= self.config.max_range_m
            detected = in_range & (detect_draw < self.config.detection_probability)
            for k in np.flatnonzero(detected):
                per_scan[k].append(RadarMeasurement(float(times[k]), *map(float, noisy[k])))
                per_scan_labels[k].append(i)
        return [
            MergedScan(float(times[k]), tuple(per_scan[k]), tuple(per_scan_labels[k]))
            for k in range(n)
        ]
