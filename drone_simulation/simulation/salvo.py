"""Multi-target salvo: one interceptor per target, per-target chains.

Phase A: each target runs its own radar + Kalman chain, fed only with
that target's observations — data association is bypassed by truth
labels (the merged stream with association lives in
``estimation/multi_tracker.py``, Phase B). Interceptor ``i`` is flown
against its paired target with its own launch site, delay, and heading
offset.

Phase C (:func:`run_closed_loop_salvo`) closes the loop:

1. the assignment pairs interceptors with targets by minimum total
   predicted intercept time, computed from the tracks at
   ``decision_time_s`` (before any kill can occur),
2. each interceptor flies guided by its assigned target's *track*
   (causal, realistic mode) or the truth,
3. a hit kills the target: its radar detections stop at the kill time,
   its track ends there, and the chains are rebuilt — iterated to a
   fixed point (kill times stable; typically 2 iterations).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from config import ClosedLoopSalvoConfig, SalvoConfig, SimulationConfig
from estimation.kalman_filter import RadarTracker, TrackHistory
from models.radar_measurement import RadarObservation
from models.state import Trajectory
from simulation.interceptor import InterceptorResult, _track_state_at, lead_intercept_time, simulate_intercept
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


def _truncate_observations(
    observations: list[RadarObservation], kill_time: float | None
) -> list[RadarObservation]:
    """Drop all observations after the kill time (target destroyed)."""
    if kill_time is None:
        return list(observations)
    return [o for o in observations if o.timestamp <= kill_time]


def _target_chain(
    truth: Trajectory, base: SimulationConfig, seed: int | None, kill_time: float | None
) -> tuple[TrackHistory, list[RadarObservation]]:
    """Build one target's radar + KF chain, truncated at its kill time."""
    rng = np.random.default_rng(None if seed is None else seed)
    observations = RadarSimulator(base.radar, rng).simulate(truth)
    truncated = _truncate_observations(observations, kill_time)
    assumed_noise = base.kalman.measurement_noise or base.radar.noise
    tracker = RadarTracker(base.kalman, base.radar.position_m, assumed_noise)
    return tracker.run(truncated), truncated


def assign_targets(
    interceptors: tuple, tracks: list[TrackHistory], decision_time_s: float
) -> tuple[int, ...]:
    """Pair interceptors with tracks, minimising total predicted intercept time.

    Cost of interceptor ``i`` engaging the target behind ``track[j]`` is
    the analytic lead-intercept time from the interceptor's launch site
    against the track state at ``decision_time_s`` (predicted forward from
    the last scan). Infeasible pairings (interceptor slower than the
    target on that geometry) cost 1e9. Optimal permutation for small N.
    """
    n = len(interceptors)
    cue = np.zeros(3)
    cost = np.full((n, n), np.inf)
    for i, interceptor in enumerate(interceptors):
        for j, track in enumerate(tracks):
            t_ref = max(decision_time_s, float(track.times[0]))
            p_t, v_t = _track_state_at(track, t_ref, cue, cue)
            t = lead_intercept_time(p_t, v_t, np.asarray(interceptor.launch_position_m, float), interceptor.speed_mps)
            cost[i, j] = t if t is not None else 1e9
    best_perm, best_cost = tuple(range(n)), np.inf
    for perm in itertools.permutations(range(n)):
        c = float(sum(cost[i, perm[i]] for i in range(n)))
        if c < best_cost:
            best_cost, best_perm = c, tuple(perm)
    return best_perm


@dataclass(frozen=True)
class ClosedLoopSalvoResult:
    """Closed-loop salvo outcome.

    Attributes:
        assignment: Per interceptor: the index of the target it engaged.
        engagements: Final per-target chains and interceptor flights,
            ordered by interceptor index.
        kill_times: Per target: time of its kill (``None`` = survived).
        iterations: Fixed-point iterations performed.
        converged: True when the kill times stopped changing.
    """

    assignment: tuple[int, ...]
    engagements: tuple[TargetEngagement, ...]
    kill_times: tuple[float | None, ...]
    iterations: int
    converged: bool


def run_closed_loop_salvo(
    salvo: ClosedLoopSalvoConfig, base: SimulationConfig, seed: int | None = 42
) -> ClosedLoopSalvoResult:
    """Closed-loop salvo: assignment, track guidance, kills end detections.

    The kill-time fixed point: an iteration builds each target's radar +
    KF chain truncated at the current kill-time estimate, flies the
    interceptors on those chains, and updates the kill times from the
    flights. Converged when the kill times repeat — the final chains,
    tracks, and flights are then mutually consistent.

    Args:
        salvo: Targets paired by index with interceptor configurations,
            plus guidance source, decision time, and iteration cap.
        base: Shared configuration (radar, tracker, time span).
        seed: Base seed; target ``i`` uses ``seed + i``.

    Returns:
        :class:`ClosedLoopSalvoResult`.
    """
    n = len(salvo.targets)
    truths = [simulate_target(t, base.time) for t in salvo.targets]

    # Assignment from the early (untruncated) tracks: no kill can have
    # happened by the decision time.
    decision_tracks = [
        _target_chain(truths[j], base, None if seed is None else seed + j, None)[0] for j in range(n)
    ]
    assignment = assign_targets(salvo.interceptors, decision_tracks, salvo.decision_time_s)

    kill_times: list[float | None] = [None] * n
    engagements: tuple[TargetEngagement, ...] = ()
    converged = False
    iterations = 0
    for _ in range(salvo.max_iterations):
        iterations += 1
        built: list[TargetEngagement] = []
        new_kill: list[float | None] = [None] * n
        for i in range(n):
            j = assignment[i]
            track, observations = _target_chain(truths[j], base, None if seed is None else seed + j, kill_times[j])
            ic = salvo.interceptors[i]
            res = simulate_intercept(
                salvo.targets[j].initial_position_m,
                salvo.targets[j].velocity_mps,
                ic,
                target_track=track if ic.guidance_source == "track" else None,
                target_trajectory=truths[j],
            )
            built.append(TargetEngagement(truths[j], observations, track, res))
            if res.intercept:
                new_kill[j] = res.intercept_time
        converged = new_kill == kill_times
        kill_times = new_kill
        engagements = tuple(built)
        if converged:
            break

    return ClosedLoopSalvoResult(
        assignment=assignment,
        engagements=engagements,
        kill_times=tuple(kill_times),
        iterations=iterations,
        converged=converged,
    )
