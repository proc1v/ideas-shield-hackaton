"""Radar measurement data models.

Angles are stored in degrees following the project convention
(azimuth clockwise from North in [0, 360), elevation above horizon).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RadarMeasurement:
    """A single radar measurement (either ideal or noisy).

    Attributes:
        timestamp: Measurement time [s].
        range_m: Slant range [m].
        azimuth_deg: Azimuth, clockwise from North [deg].
        elevation_deg: Elevation above horizon [deg].
        radial_velocity_mps: Range rate, positive receding [m/s].
    """

    timestamp: float
    range_m: float
    azimuth_deg: float
    elevation_deg: float
    radial_velocity_mps: float

    def as_array(self) -> FloatArray:
        """``[range, azimuth_deg, elevation_deg, radial_velocity]``."""
        return np.array([self.range_m, self.azimuth_deg, self.elevation_deg, self.radial_velocity_mps])


@dataclass(frozen=True)
class RadarObservation:
    """Outcome of one radar scan: ground truth plus (possibly missing) detection.

    Attributes:
        truth: Noise-free measurement of the true target state.
        measured: Noisy, biased measurement, or ``None`` if not detected.
        in_range: Whether the target was within the radar's max range.
    """

    truth: RadarMeasurement
    measured: RadarMeasurement | None
    in_range: bool

    @property
    def timestamp(self) -> float:
        return self.truth.timestamp

    @property
    def detected(self) -> bool:
        return self.measured is not None


@dataclass(frozen=True)
class MergedScan:
    """One merged radar scan over all targets (multi-target mode).

    The detections are what any tracker sees — **unlabelled**. The truth
    labels exist for evaluation only (association quality, per-target
    RMSE) and must never reach the tracking logic.

    Attributes:
        time: Scan time [s].
        detections: Measurement of every detected target in this scan.
        truth_labels: Target index of each detection (evaluation only).
    """

    time: float
    detections: tuple[RadarMeasurement, ...]
    truth_labels: tuple[int | None, ...]

    def __post_init__(self) -> None:
        if len(self.truth_labels) != len(self.detections):
            raise ValueError("truth_labels must match detections")


def observations_to_arrays(observations: list[RadarObservation]) -> dict[str, FloatArray]:
    """Stack a list of observations into column arrays for analysis/plotting.

    Returns:
        Dict with keys ``time`` ``(N,)``, ``truth`` ``(N, 4)``, ``measured``
        ``(N, 4)`` (NaN rows for missed detections) and ``detected`` ``(N,)`` bool.
    """
    n = len(observations)
    time = np.array([o.timestamp for o in observations], dtype=float)
    truth = np.array([o.truth.as_array() for o in observations], dtype=float).reshape(n, 4)
    measured = np.full((n, 4), np.nan)
    detected = np.zeros(n, dtype=bool)
    for i, o in enumerate(observations):
        if o.measured is not None:
            measured[i] = o.measured.as_array()
            detected[i] = True
    return {"time": time, "truth": truth, "measured": measured, "detected": detected}
