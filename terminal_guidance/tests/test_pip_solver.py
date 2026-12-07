"""Unit tests for PIP solver and multi-target selection."""

import numpy as np

from onboard.pip_solver import select_best_target, solve_intercept
from sim.radar_sim import RadarTrack


def test_exact_intercept_geometry():
    p0 = np.array([0.0, 0.0, 0.0])
    pt = np.array([600.0, -500.0, -800.0])
    vt = np.array([0.0, 50.0, 0.0])
    v_int = 110.0
    t_climb = 2.0

    sol = solve_intercept(p0, pt, vt, v_int, climb_lead_s=t_climb)
    assert sol.feasible
    t = sol.time_to_intercept_s
    assert t > t_climb

    # Verify target position at t matches reachable sphere radius v_int * (t - t_climb)
    tgt_at_t = pt + vt * t
    np.testing.assert_allclose(sol.pip_ned, tgt_at_t, atol=1e-6)
    dist_flown = np.linalg.norm(sol.pip_ned - p0)
    assert np.isclose(dist_flown, v_int * (t - t_climb), atol=1e-4)
    assert 0.0 <= sol.crossing_angle_deg <= 180.0


def test_multi_target_selection_prefers_in_envelope_perpendicular():
    p0 = np.array([0.0, 0.0, 0.0])
    tracks = [
        # Track 1: ideal crossing inside 400-1000 m envelope
        RadarTrack(
            track_id=1,
            timestamp_s=0.0,
            pos_ned=np.array([520.0, -450.0, -700.0]),
            vel_ned=np.array([0.0, 50.0, 0.0]),
        ),
        # Track 2: much farther outside optimal envelope
        RadarTrack(
            track_id=2,
            timestamp_s=0.0,
            pos_ned=np.array([1500.0, -1800.0, -900.0]),
            vel_ned=np.array([0.0, 50.0, 0.0]),
        ),
    ]
    best, should_launch = select_best_target(p0, tracks, v_interceptor=105.0, climb_lead_s=2.0)
    assert best is not None
    assert best.track_id == 1
    assert should_launch is True
