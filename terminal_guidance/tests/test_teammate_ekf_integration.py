"""Tests for proc1v/ideas-shield-hackaton ENU spherical EKF radar & maneuvering target integration."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from onboard.radar_ekf import (
    SphericalRadarConfig,
    SphericalRadarEKFSimulator,
    cartesian_to_radar,
    enu_to_ned,
    ned_to_enu,
    radar_measurement_function,
    radar_measurement_jacobian,
    radar_to_cartesian,
    spherical_to_enu_jacobian,
)
from sim.target_sim import TargetSimulator, TargetSpec
from sim.world import load_yaml, run_simulation


ROOT = Path(__file__).resolve().parent.parent


def test_enu_ned_and_spherical_roundtrip() -> None:
    rng = np.random.default_rng(7)
    radar_pos_enu = np.array([120.0, -80.0, 25.0], dtype=np.float64)
    for _ in range(25):
        v = rng.normal(0.0, 500.0, size=3)
        np.testing.assert_allclose(enu_to_ned(ned_to_enu(v)), v, atol=1e-12)
        np.testing.assert_allclose(ned_to_enu(enu_to_ned(v)), v, atol=1e-12)

        pos_enu = radar_pos_enu + rng.uniform([200.0, -800.0, 50.0], [1500.0, 900.0, 900.0])
        vel_enu = rng.uniform(-60.0, 60.0, size=3)
        r, az, el, _ = cartesian_to_radar(pos_enu, vel_enu, radar_pos_enu)
        rec = radar_to_cartesian(r, az, el, radar_pos_enu)
        np.testing.assert_allclose(rec, pos_enu, atol=1e-8)


def test_radar_jacobians_match_finite_differences() -> None:
    radar_pos_enu = np.array([15.0, -30.0, 5.0], dtype=np.float64)
    state = np.array([850.0, -620.0, 740.0, 42.0, -18.0, 2.5], dtype=np.float64)
    H = radar_measurement_jacobian(state, radar_pos_enu)

    eps = 1e-6
    H_fd = np.zeros_like(H)
    for i in range(6):
        dp = np.zeros(6, dtype=np.float64)
        dp[i] = eps
        f_p = radar_measurement_function(state + dp, radar_pos_enu)
        f_m = radar_measurement_function(state - dp, radar_pos_enu)
        H_fd[:, i] = (f_p - f_m) / (2.0 * eps)
    np.testing.assert_allclose(H, H_fd, atol=1e-6, rtol=1e-5)

    r_m, az_deg, el_deg, _ = cartesian_to_radar(state[:3], state[3:], radar_pos_enu)
    sph = np.array([r_m, np.radians(az_deg), np.radians(el_deg)], dtype=np.float64)
    J = spherical_to_enu_jacobian(sph[0], sph[1], sph[2])
    J_fd = np.zeros_like(J)
    for i in range(3):
        ds = np.zeros(3, dtype=np.float64)
        ds[i] = eps
        p_p = radar_to_cartesian(
            sph[0] + ds[0], np.degrees(sph[1] + ds[1]), np.degrees(sph[2] + ds[2]), radar_pos_enu
        )
        p_m = radar_to_cartesian(
            sph[0] - ds[0], np.degrees(sph[1] - ds[1]), np.degrees(sph[2] - ds[2]), radar_pos_enu
        )
        J_fd[:, i] = (p_p - p_m) / (2.0 * eps)
    np.testing.assert_allclose(J, J_fd, atol=1e-5, rtol=1e-5)


def test_maneuvering_target_turn_and_segments() -> None:
    # Moving North (+N) in NED with positive turn_rate_deg_s (+9 deg/s CCW in ENU = left turn toward West)
    spec = TargetSpec(
        target_id=1,
        pos_ned=np.array([0.0, 0.0, -700.0]),
        vel_ned=np.array([50.0, 0.0, 0.0]),
        turn_rate_deg_s=9.0,
    )
    sim = TargetSimulator([spec])
    dt = 0.02
    for _ in range(500):  # 10 s -> +90 deg left turn (North -> West)
        sim.step(dt)
    st = sim.get_target(1)
    np.testing.assert_allclose(np.linalg.norm(st.vel_ned), 50.0, atol=1e-8)
    assert st.pos_ned[2] == -700.0
    # After 90 deg CCW left turn from North, velocity points West (-E)
    np.testing.assert_allclose(st.vel_ned, np.array([0.0, -50.0, 0.0]), atol=1e-6)

    # Segmented turn: 5s straight, 5s +6 deg/s (+30 deg), then straight
    seg_spec = TargetSpec(
        target_id=2,
        pos_ned=np.array([0.0, 0.0, -600.0]),
        vel_ned=np.array([0.0, 50.0, 0.0]),  # East
        turn_segments=((5.0, 0.0), (5.0, 6.0)),
    )
    sim_seg = TargetSimulator([seg_spec])
    for _ in range(250):
        sim_seg.step(dt)
    np.testing.assert_allclose(sim_seg.get_target(2).vel_ned, [0.0, 50.0, 0.0], atol=1e-8)
    for _ in range(250):  # +30 deg CCW from East -> cos(30) East + sin(30) North
        sim_seg.step(dt)
    v_after_turn = sim_seg.get_target(2).vel_ned.copy()
    expected = np.array([50.0 * np.sin(np.radians(30.0)), 50.0 * np.cos(np.radians(30.0)), 0.0])
    np.testing.assert_allclose(v_after_turn, expected, atol=1e-5)
    for _ in range(100):  # stays straight after segments finish
        sim_seg.step(dt)
    np.testing.assert_allclose(sim_seg.get_target(2).vel_ned, v_after_turn, atol=1e-8)


def test_spherical_ekf_radar_warmup_convergence_and_coasting() -> None:
    tgt_sim = TargetSimulator(
        [
            TargetSpec(
                target_id=1,
                pos_ned=np.array([600.0, -1800.0, -750.0]),
                vel_ned=np.array([0.0, 50.0, 0.0]),
            )
        ]
    )

    for ekf_mode in ("ekf", "converted"):
        tgt_sim.reset()
        radar = SphericalRadarEKFSimulator(
            config=SphericalRadarConfig(
                update_hz=2.0,
                detection_probability=0.85,
                ekf_mode=ekf_mode,
                process_noise_psd=0.5,
                min_updates_to_emit=2,
            ),
            seed=99,
        )
        # First scan at t=0 initializes state with v=0 -> min_updates_to_emit=2 suppresses emission
        tracks0, fresh0 = radar.poll(0.0, tgt_sim)
        assert fresh0
        assert tracks0 == []

        # Run 10 seconds at 50 Hz; EKF should track position & velocity accurately even with missed scans
        last_tracks = []
        for k in range(1, 501):
            tgt_sim.step(0.02)
            t_s = k * 0.02
            tracks, _ = radar.poll(t_s, tgt_sim)
            if tracks:
                last_tracks = tracks

        assert len(last_tracks) == 1
        true_t = tgt_sim.get_target(1)
        pos_err = float(np.linalg.norm(last_tracks[0].pos_ned - true_t.pos_ned))
        vel_err = float(np.linalg.norm(last_tracks[0].vel_ned - true_t.vel_ned))
        assert pos_err < 25.0, f"{ekf_mode} pos_err too large: {pos_err:.2f}"
        assert vel_err < 8.0, f"{ekf_mode} vel_err too large: {vel_err:.2f}"


def test_closed_loop_spherical_ekf_maneuver_scenario() -> None:
    sc_cfg = load_yaml(ROOT / "configs/scenarios/molniya_ekf_maneuver.yaml")
    phases: list[str] = []

    def _cb(_raw: np.ndarray, _hud: np.ndarray, hud: dict) -> bool:
        phases.append(str(hud.get("phase", "")))
        return True

    res = run_simulation(sc_cfg, frame_callback=_cb)
    assert res.hit, f"Expected HIT on molniya_ekf_maneuver, got CPA={res.cpa_m:.3f}m"
    assert res.cpa_m <= 1.5
    assert "OPTICAL_HANDOVER" in phases
    assert "TERMINAL_OPTICAL_PN" in phases
    assert res.optical_lock_first_range_m <= 1050.0
    assert res.optical_lock_pct_terminal >= 75.0
