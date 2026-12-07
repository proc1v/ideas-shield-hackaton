"""Tactical ground radar simulator (10-20 km range, 1-5 Hz update rate)."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.target_sim import TargetSimulator


@dataclass(frozen=True)
class RadarTrack:
    track_id: int
    timestamp_s: float
    pos_ned: np.ndarray
    vel_ned: np.ndarray


class TacticalRadarSimulator:
    """Generates noisy multi-target tracks within 10-20 km range at 1-5 Hz."""

    def __init__(
        self,
        radar_pos_ned: np.ndarray | None = None,
        max_range_m: float = 20000.0,
        update_hz: float = 4.0,
        sigma_pos_m: float = 15.0,
        sigma_alt_m: float = 12.0,
        sigma_vel_m_s: float = 2.5,
        seed: int = 123,
    ) -> None:
        self.radar_pos_ned = (
            np.asarray(radar_pos_ned, dtype=np.float64)
            if radar_pos_ned is not None
            else np.zeros(3, dtype=np.float64)
        )
        self.max_range_m = float(max_range_m)
        self.period_s = 1.0 / max(0.5, float(update_hz))
        self.sigma_pos_m = float(sigma_pos_m)
        self.sigma_alt_m = float(sigma_alt_m)
        self.sigma_vel_m_s = float(sigma_vel_m_s)
        self.rng = np.random.default_rng(seed)
        self._last_scan_s = -1e9
        self._cached_tracks: list[RadarTrack] = []

    def reset(self) -> None:
        self._last_scan_s = -1e9
        self._cached_tracks = []

    def poll(self, time_s: float, target_sim: TargetSimulator) -> tuple[list[RadarTrack], bool]:
        """Return (tracks, is_fresh_scan) at simulation time_s."""
        if time_s - self._last_scan_s + 1e-9 < self.period_s:
            return self._cached_tracks, False

        self._last_scan_s = time_s
        tracks: list[RadarTrack] = []
        for t in target_sim.all_targets():
            dist = float(np.linalg.norm(t.pos_ned - self.radar_pos_ned))
            if dist <= self.max_range_m:
                pos_noise = np.array(
                    [
                        self.rng.normal(0.0, self.sigma_pos_m),
                        self.rng.normal(0.0, self.sigma_pos_m),
                        self.rng.normal(0.0, self.sigma_alt_m),
                    ],
                    dtype=np.float64,
                )
                vel_noise = self.rng.normal(0.0, self.sigma_vel_m_s, size=3)
                tracks.append(
                    RadarTrack(
                        track_id=t.target_id,
                        timestamp_s=time_s,
                        pos_ned=t.pos_ned + pos_noise,
                        vel_ned=t.vel_ned + vel_noise,
                    )
                )
        self._cached_tracks = tracks
        return tracks, True
