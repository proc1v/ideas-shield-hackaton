"""Cross-stack ground-truth conformance: same scenario => same trajectories.

For every canonical scenario, drone_simulation's ENU motion models
(``simulation.target_motion``) and terminal_guidance's NED stepper
(``sim.target_sim.TargetSimulator``) must produce identical position and
velocity samples (frame-converted), to floating-point tolerance.

This is the drift guard for the copied motion model: if either side
changes integration order, turn-rate quantization, or schedule
semantics, these tests fail.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from scenario_io import FRAME_ENU, FRAME_NED, load_scenario

from sim.target_sim import TargetSimulator, TargetSpec

from simulation.target_motion import (
    simulate_coordinated_turn,
    simulate_constant_velocity,
    simulate_turn_schedule,
)

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "drone_simulation" / "scenarios"
ALL_SCENARIOS = sorted(SCENARIO_DIR.glob("*.yaml"))

TOL = 1e-9


def enu_state_to_ned(state: np.ndarray) -> np.ndarray:
    """[E, N, U, vE, vN, vU] -> [N, E, -U, vN, vE, -vU]."""
    return np.array(
        [state[1], state[0], -state[2], state[4], state[3], -state[5]],
        dtype=np.float64,
    )


def _truth_trajectory(target_enu: dict, duration_s: float, dt_s: float):
    pos0 = np.asarray(target_enu["initial_position_m"], dtype=np.float64)
    vel0 = np.asarray(target_enu["velocity_mps"], dtype=np.float64)
    segments = tuple(target_enu["turn_segments"])
    if segments:
        return simulate_turn_schedule(pos0, vel0, duration_s, dt_s, segments)
    rate = target_enu["turn_rate_deg_s"]
    if rate != 0.0:
        return simulate_coordinated_turn(pos0, vel0, duration_s, dt_s, rate)
    return simulate_constant_velocity(pos0, vel0, duration_s, dt_s)


@pytest.mark.parametrize("path", ALL_SCENARIOS, ids=lambda p: p.stem)
def test_target_stepper_matches_drone_simulation(path):
    scn = load_scenario(path)
    targets_enu = scn.target_list(FRAME_ENU)
    targets_ned = scn.target_list(FRAME_NED)

    if any(t["weave_amp_m_s"] > 0.0 or t["weave_freq_hz"] > 0.0 for t in targets_ned):
        pytest.skip("weave is a terminal_guidance-only extension (no counterpart)")

    specs = [
        TargetSpec(
            target_id=t["id"],
            pos_ned=np.asarray(t["initial_position_m"], dtype=np.float64),
            vel_ned=np.asarray(t["velocity_mps"], dtype=np.float64),
            turn_rate_deg_s=t["turn_rate_deg_s"],
            turn_segments=tuple(t["turn_segments"]),
        )
        for t in targets_ned
    ]
    sim = TargetSimulator(specs)
    enu_by_id = {t["id"]: t for t in targets_enu}

    dt = scn.dt_s
    n_steps = int(np.floor(scn.duration_s / dt + 1e-9))

    all_pos = {tid: [sim.targets[tid].pos_ned.copy()] for tid in sim.targets}
    all_vel = {tid: [sim.targets[tid].vel_ned.copy()] for tid in sim.targets}
    for _ in range(n_steps):
        sim.step(dt)
        for tid in sim.targets:
            all_pos[tid].append(sim.targets[tid].pos_ned.copy())
            all_vel[tid].append(sim.targets[tid].vel_ned.copy())

    for tid in sorted(sim.targets):
        truth = _truth_trajectory(enu_by_id[tid], scn.duration_s, dt)
        assert len(truth.times) == n_steps + 1
        for k in range(n_steps + 1):
            expected = enu_state_to_ned(truth.states[k])
            np.testing.assert_allclose(
                all_pos[tid][k], expected[:3], atol=TOL, rtol=0.0,
                err_msg=f"{path.name} target {tid} position sample {k}",
            )
            np.testing.assert_allclose(
                all_vel[tid][k], expected[3:], atol=TOL, rtol=0.0,
                err_msg=f"{path.name} target {tid} velocity sample {k}",
            )


def test_turn_polarity_is_physical_left_turn():
    """Positive turn rate turns East towards North (ENU) and North towards
    West (NED) — the same left turn seen from above in both frames."""
    dt = 0.1

    # drone_simulation: flying East in ENU (+x), left turn gains +North (+y).
    traj = simulate_coordinated_turn(
        np.zeros(3), np.array([50.0, 0.0, 0.0]), dt, dt, 10.0
    )
    assert traj.states[1, 4] > 0.0  # vNorth became positive

    # terminal_guidance: flying East in NED (+y); the same left turn swings the
    # nose towards North, which is +x in NED.
    spec = TargetSpec(
        target_id=1,
        pos_ned=np.zeros(3),
        vel_ned=np.array([0.0, 50.0, 0.0]),
        turn_rate_deg_s=10.0,
    )
    sim = TargetSimulator([spec])
    sim.step(dt)
    assert sim.targets[1].vel_ned[0] > 0.0  # vNorth (NED x) became positive


def test_off_grid_segment_boundaries_match():
    """Segment durations that are not integer multiples of dt must quantize
    identically on both sides (regression for the round()-vs-strict-< bug)."""
    pos_enu = np.array([100.0, 200.0, 300.0])
    vel_enu = np.array([10.0, 5.0, -1.0])
    # 26.06 s / 8.69 s are not multiples of dt=0.1 (values from slalom_chase).
    segments = ((26.06, 9.21), (8.69, -11.51), (5.0, 0.0))
    duration_s = 60.0
    dt = 0.1

    truth = simulate_turn_schedule(pos_enu, vel_enu, duration_s, dt, segments)

    init_ned = enu_state_to_ned(np.concatenate([pos_enu, vel_enu]))
    spec = TargetSpec(
        target_id=1,
        pos_ned=init_ned[:3].copy(),
        vel_ned=init_ned[3:].copy(),
        turn_segments=segments,
    )
    sim = TargetSimulator([spec])
    n_steps = int(np.floor(duration_s / dt + 1e-9))
    positions = [init_ned[:3].copy()]
    velocities = [init_ned[3:].copy()]
    for _ in range(n_steps):
        sim.step(dt)
        positions.append(sim.targets[1].pos_ned.copy())
        velocities.append(sim.targets[1].vel_ned.copy())

    assert len(truth.times) == n_steps + 1
    for k in range(n_steps + 1):
        expected = enu_state_to_ned(truth.states[k])
        np.testing.assert_allclose(positions[k], expected[:3], atol=TOL, rtol=0.0)
        np.testing.assert_allclose(velocities[k], expected[3:], atol=TOL, rtol=0.0)
