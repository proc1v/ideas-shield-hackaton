"""Phase B multi-target tracking: merged stream, gated GNN association."""

import dataclasses

import numpy as np
import pytest

from config import CROSSING_TRANSITS, CROSSING_DURATION_S, DEFAULT_CONFIG
from estimation.multi_tracker import MultiTracker, majority_labels, rmse_by_label, swap_count
from simulation.radar_simulator import RadarSimulator
from simulation.target_motion import simulate_target


def _run_crossing(seed=DEFAULT_CONFIG.seed, detection_probability=None):
    time = dataclasses.replace(DEFAULT_CONFIG.time, duration_s=CROSSING_DURATION_S)
    truths = [simulate_target(t, time) for t in CROSSING_TRANSITS]
    radar_cfg = DEFAULT_CONFIG.radar
    if detection_probability is not None:
        radar_cfg = dataclasses.replace(radar_cfg, detection_probability=detection_probability)
    rng = np.random.default_rng(seed)
    scans = RadarSimulator(radar_cfg, rng).simulate_multi(truths)
    tracker = MultiTracker(DEFAULT_CONFIG.kalman, DEFAULT_CONFIG.radar.position_m, DEFAULT_CONFIG.radar.noise)
    return truths, tracker.run(scans)


def test_merged_scans_carry_valid_labels():
    time = dataclasses.replace(DEFAULT_CONFIG.time, duration_s=CROSSING_DURATION_S)
    truths = [simulate_target(t, time) for t in CROSSING_TRANSITS]
    rng = np.random.default_rng(DEFAULT_CONFIG.seed)
    scans = RadarSimulator(DEFAULT_CONFIG.radar, rng).simulate_multi(truths)
    assert len(scans) == int(CROSSING_DURATION_S * DEFAULT_CONFIG.radar.update_rate_hz) + 1
    for scan in scans:
        assert len(scan.truth_labels) == len(scan.detections)
        assert all(0 <= label < len(truths) for label in scan.truth_labels)


def test_crossing_transits_two_persistent_tracks():
    """Two crossing targets: two tracks, born at scan 0, alive to the end."""
    truths, res = _run_crossing()
    assert len(res.tracks) == 2
    assert res.deleted_track_ids == []
    assert res.track_ids == sorted(res.track_ids)
    for history in res.tracks:
        assert history.times[0] == pytest.approx(0.0)
        assert history.times[-1] == pytest.approx(CROSSING_DURATION_S)
    assert majority_labels(res) == [0, 1]
    assert swap_count(res) == 0  # the gated GNN held the pairing through the crossing
    rmse = rmse_by_label(res, truths)
    assert all(v < 15.0 for v in rmse.values())  # measured: ~8.7 / ~7.5 m


def test_scattered_misses_do_not_delete_tracks():
    """Regression: the miss counter must reset on updates, not accumulate.

    With Pd = 0.9 single-scan misses are common; the buggy counter
    accumulated them and deleted actively-tracked tracks every ~30 s
    (16-track churn). The fixed lifecycle keeps exactly 2 tracks.
    """
    truths, res = _run_crossing(detection_probability=0.9)
    assert len(res.tracks) == 2
    assert res.deleted_track_ids == []
    assert majority_labels(res) == [0, 1]


def test_per_target_rmse_matches_single_target_quality():
    """Multi-tracker per-target RMSE is in the same class as the CV filter."""
    truths, res = _run_crossing()
    rmse = rmse_by_label(res, truths)
    assert max(rmse.values()) < 15.0
