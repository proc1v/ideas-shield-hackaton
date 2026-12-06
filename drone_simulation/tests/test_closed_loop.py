"""Phase C closed-loop salvo: assignment, track guidance, kills end tracks."""

import dataclasses

import numpy as np
import pytest

from config import CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG
from simulation.salvo import assign_targets, run_closed_loop_salvo


def test_closed_loop_hits_and_kills_every_target():
    res = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG)
    assert res.converged
    assert res.kill_times.count(None) == 0  # every target killed
    for eng in res.engagements:
        assert eng.interceptor.intercept
        assert eng.interceptor.miss_distance_m <= eng.interceptor.config.capture_radius_m


def test_kills_truncate_radar_chains():
    """A destroyed target stops producing detections; its track ends there."""
    res = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG)
    for j, eng in enumerate(res.engagements):
        kill = res.kill_times[j]
        assert kill is not None
        assert eng.observations[-1].timestamp <= kill + 1e-9          # no detections after the kill
        assert eng.track.times[-1] <= kill + 0.5 + 1e-9               # track ends within one scan interval
        assert eng.track.times[-1] > kill - 1.0                       # but covers the engagement


def test_assignment_is_a_permutation_and_deterministic():
    a = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG)
    b = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG)
    n = len(CLOSED_LOOP_SALVO_CONFIG.targets)
    assert sorted(a.assignment) == list(range(n))                     # bijection: every target covered
    assert a.assignment == b.assignment
    assert a.kill_times == b.kill_times


def test_assignment_minimises_total_predicted_intercept_time():
    """The chosen pairing must beat the swapped pairing on predicted time."""
    from simulation.interceptor import _track_state_at, lead_intercept_time
    from simulation.salvo import _target_chain

    res = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG)
    interceptors = CLOSED_LOOP_SALVO_CONFIG.interceptors
    n = len(interceptors)
    times = np.full((n, n), np.inf)
    for j in range(n):
        track, _ = _target_chain(res.engagements[j].truth, DEFAULT_CONFIG, DEFAULT_CONFIG.seed + j, None)
        for i, ic in enumerate(interceptors):
            p_t, v_t = _track_state_at(track, CLOSED_LOOP_SALVO_CONFIG.decision_time_s, np.zeros(3), np.zeros(3))
            t = lead_intercept_time(p_t, v_t, np.asarray(ic.launch_position_m, float), ic.speed_mps)
            times[i, j] = t if t is not None else 1e9
    identity = float(sum(times[i, i] for i in range(n)))
    if n == 2:
        swapped = float(times[0, 1] + times[1, 0])
        assert identity <= swapped
    assert res.assignment == tuple(range(n))


def test_closed_loop_truth_guided_also_works():
    cfg = dataclasses.replace(CLOSED_LOOP_SALVO_CONFIG, guidance_source="truth")
    res = run_closed_loop_salvo(cfg, DEFAULT_CONFIG)
    assert res.converged
    for eng in res.engagements:
        assert eng.interceptor.intercept


def test_closed_loop_rejects_unknown_guidance_source():
    with pytest.raises(ValueError):
        cfg = dataclasses.replace(CLOSED_LOOP_SALVO_CONFIG, guidance_source="magic")
        run_closed_loop_salvo(cfg, DEFAULT_CONFIG)


def test_closed_loop_iterates_within_cap():
    res = run_closed_loop_salvo(CLOSED_LOOP_SALVO_CONFIG, DEFAULT_CONFIG)
    assert 1 <= res.iterations <= CLOSED_LOOP_SALVO_CONFIG.max_iterations
