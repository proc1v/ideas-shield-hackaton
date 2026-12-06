"""Predicted Intercept Point (PIP) solver and multi-target selection."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.radar_sim import RadarTrack


@dataclass(frozen=True)
class InterceptSolution:
    track_id: int
    feasible: bool
    time_to_intercept_s: float
    pip_ned: np.ndarray
    intercept_range_m: float
    crossing_angle_deg: float
    score: float


def solve_intercept(
    launch_pos_ned: np.ndarray,
    target_pos_ned: np.ndarray,
    target_vel_ned: np.ndarray,
    v_interceptor: float,
    climb_lead_s: float = 0.0,
    track_id: int = 0,
) -> InterceptSolution:
    """Solve ||(p_t - p_0) + v_t * t|| = v_m * max(t - t_climb, 0) for earliest t > t_climb."""
    p0 = np.asarray(launch_pos_ned, dtype=np.float64)
    pt = np.asarray(target_pos_ned, dtype=np.float64)
    vt = np.asarray(target_vel_ned, dtype=np.float64)
    v = float(max(v_interceptor, 1.0))
    tc = float(max(climb_lead_s, 0.0))

    dp = pt - p0
    a = float(np.dot(vt, vt) - v * v)
    b = float(2.0 * np.dot(dp, vt) + 2.0 * v * v * tc)
    c = float(np.dot(dp, dp) - v * v * tc * tc)

    t_sol: float | None = None
    if abs(a) < 1e-8:
        if abs(b) > 1e-8:
            t_cand = -c / b
            if t_cand > tc + 1e-4:
                t_sol = t_cand
    else:
        disc = b * b - 4.0 * a * c
        if disc >= 0.0:
            sqrt_d = np.sqrt(disc)
            roots = [(-b - sqrt_d) / (2.0 * a), (-b + sqrt_d) / (2.0 * a)]
            valid = [r for r in roots if r > tc + 1e-4]
            if valid:
                t_sol = min(valid)

    if t_sol is None:
        return InterceptSolution(
            track_id=track_id,
            feasible=False,
            time_to_intercept_s=float("inf"),
            pip_ned=pt.copy(),
            intercept_range_m=float(np.linalg.norm(dp)),
            crossing_angle_deg=0.0,
            score=-1e9,
        )

    pip = pt + vt * t_sol
    los_vec = pip - p0
    rng = float(np.linalg.norm(los_vec))

    vt_norm = float(np.linalg.norm(vt))
    if rng > 1e-3 and vt_norm > 1e-3:
        cos_ang = float(np.clip(np.dot(los_vec, vt) / (rng * vt_norm), -1.0, 1.0))
        cross_deg = float(np.degrees(np.arccos(cos_ang)))
    else:
        cross_deg = 90.0

    # Score: prefer PIP inside 400-1000 m, crossing angle near 90 deg, shorter t_int
    in_zone = 400.0 <= rng <= 1000.0
    perp_penalty = abs(cross_deg - 90.0) / 90.0
    range_penalty = 0.0 if in_zone else min(abs(rng - 400.0), abs(rng - 1000.0)) / 300.0
    score = (100.0 if in_zone else 20.0) - 25.0 * perp_penalty - 15.0 * range_penalty - 0.5 * t_sol

    return InterceptSolution(
        track_id=track_id,
        feasible=True,
        time_to_intercept_s=float(t_sol),
        pip_ned=pip,
        intercept_range_m=rng,
        crossing_angle_deg=cross_deg,
        score=float(score),
    )


def select_best_target(
    launch_pos_ned: np.ndarray,
    tracks: list[RadarTrack],
    v_interceptor: float,
    climb_lead_s: float = 2.0,
    min_range_m: float = 350.0,
    max_range_m: float = 1050.0,
) -> tuple[InterceptSolution | None, bool]:
    """Rank radar tracks and decide (best_solution, should_launch_now)."""
    if not tracks:
        return None, False

    sols = [
        solve_intercept(
            launch_pos_ned=launch_pos_ned,
            target_pos_ned=tr.pos_ned,
            target_vel_ned=tr.vel_ned,
            v_interceptor=v_interceptor,
            climb_lead_s=climb_lead_s,
            track_id=tr.track_id,
        )
        for tr in tracks
    ]
    feasible = [s for s in sols if s.feasible]
    if not feasible:
        return None, False

    best = max(feasible, key=lambda s: s.score)
    # Check if best target intercept falls within launch engagement envelope
    in_envelope = min_range_m <= best.intercept_range_m <= max_range_m

    # Also check if target is already passing closest approach within max_range_m
    best_track = next(tr for tr in tracks if tr.track_id == best.track_id)
    dp = best_track.pos_ned - launch_pos_ned
    approaching = float(np.dot(dp, best_track.vel_ned)) < 0.0
    should_launch = in_envelope or (not approaching and best.intercept_range_m <= max_range_m * 1.15)
    return best, bool(should_launch)
