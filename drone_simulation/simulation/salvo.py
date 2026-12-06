"""Phase A multi-target salvo: one interceptor per target, per-target chains.

Each target runs its own radar + Kalman chain, fed only with that target's
observations — data association is bypassed by truth labels (the Phase A
simplification; a merged detection stream with association is Phase B).
Interceptor ``i`` is flown against target ``i`` with its own launch site,
delay, and heading offset, and may be guided by the truth or by its own
KF track (``guidance_source``), exactly like the single-target pipeline.

Targets are simulated independently, so nothing prevents two routes from
crossing — Phase A scenarios should keep them separated to stay honest
about the bypassed association.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import SalvoConfig, SimulationConfig
from estimation.kalman_filter import RadarTracker, TrackHistory
from models.radar_measurement import RadarObservation
from models.state import Trajectory
from simulation.interceptor import InterceptorResult, simulate_intercept
from simulation.radar_simulator import RadarSimulator
from simulation.target_motion import simulate_target


@dataclass(frozen=True)
class TargetEngagement:
    """One target's full chain: truth, radar, track, and its interceptor."""

    truth: Trajectory
    observations: list[RadarObservation]
    track: TrackHistory
    interceptor: InterceptorResult


@dataclass(frozen=True)
class SalvoResult:
    """All pair-wise engagements of one salvo, in pair order."""

    engagements: tuple[TargetEngagement, ...]


def run_salvo(salvo: SalvoConfig, base: SimulationConfig, seed: int | None = 42) -> SalvoResult:
    """Run one interceptor per target, each with its own radar + KF chain.

    Args:
        salvo: Targets paired by index with interceptor configurations.
        base: Shared configuration (radar placement, noise, tracker
            settings, time span, detection probability).
        seed: Base seed; target ``i`` uses ``seed + i`` so each chain sees
            its own independent noise realisation.

    Returns:
        :class:`SalvoResult` with one :class:`TargetEngagement` per pair.
    """
    engagements = []
    for i, (target, interceptor) in enumerate(zip(salvo.targets, salvo.interceptors)):
        truth = simulate_target(target, base.time)
        rng = np.random.default_rng(None if seed is None else seed + i)
        radar = RadarSimulator(base.radar, rng)
        observations = radar.simulate(truth)
        assumed_noise = base.kalman.measurement_noise or base.radar.noise
        tracker = RadarTracker(base.kalman, base.radar.position_m, assumed_noise)
        track = tracker.run(observations)
        if len(track.times) == 0:
            raise RuntimeError(f"target {i} was never detected; check radar max range / detection probability")
        engagement_interceptor = simulate_intercept(
            target.initial_position_m,
            target.velocity_mps,
            interceptor,
            target_track=track if interceptor.guidance_source == "track" else None,
            target_trajectory=truth,
        )
        engagements.append(TargetEngagement(truth, observations, track, engagement_interceptor))
    return SalvoResult(engagements=tuple(engagements))
