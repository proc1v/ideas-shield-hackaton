"""Tests for the shared frame-annotated scenario schema and its adapters."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from scenario_io import FRAME_ENU, FRAME_NED, ScenarioError, ScenarioFile, load_scenario

from sim.scenario_adapter import load_world_scenario, shared_to_world_cfg

SCENARIO_DIR = Path(__file__).resolve().parent.parent / "drone_simulation" / "scenarios"
ALL_SCENARIOS = sorted(SCENARIO_DIR.glob("*.yaml"))

# The PR's original inline scenarios, for regression comparison.
TG_SCENARIO_DIR = (
    Path(__file__).resolve().parent.parent / "terminal_guidance" / "configs" / "scenarios"
)


def _load_yaml(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_all_canonical_scenarios_load():
    assert len(ALL_SCENARIOS) >= 7
    for path in ALL_SCENARIOS:
        scn = load_scenario(path)
        assert scn.frame in (FRAME_ENU, FRAME_NED)
        assert scn.duration_s > 0
        assert scn.dt_s > 0
        assert scn.target_list(scn.frame), path


def _same_vectors(a, b):
    """Compare every 3-vector under the canonical vector keys, recursively."""
    vector_keys = ("initial_position_m", "velocity_mps", "position_m")

    def round12(seq):
        return [round(float(x), 12) for x in seq]

    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return False
        return all(
            round12(v) == round12(b[k])
            if k in vector_keys
            else _same_vectors(v, b[k])
            for k, v in a.items()
        )
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_same_vectors(x, y) for x, y in zip(a, b))
    return a == b


@pytest.mark.parametrize("path", ALL_SCENARIOS)
def test_frame_round_trip_is_exact(path):
    """ENU -> NED -> ENU (or back) must restore every vector exactly."""
    scn = load_scenario(path)
    other = FRAME_NED if scn.frame == FRAME_ENU else FRAME_ENU
    swapped = scn.as_frame(other)
    restored = ScenarioFile(
        path=scn.path,
        name=scn.name,
        description=scn.description,
        frame=other,
        seed=scn.seed,
        raw=swapped,
    ).as_frame(scn.frame)
    assert _same_vectors(scn.raw, restored)


def test_default_tracking_matches_dataclass_defaults():
    """default_tracking.yaml must reproduce drone_simulation's DEFAULT_CONFIG."""
    from config import DEFAULT_CONFIG

    cfg = load_scenario(SCENARIO_DIR / "default_tracking.yaml").to_simulation_config()
    assert cfg == DEFAULT_CONFIG


def test_slalom_chase_matches_view_slalom_config():
    """slalom_chase.yaml must reproduce view_slalom_live.slalom_config() values."""
    cfg = load_scenario(SCENARIO_DIR / "slalom_chase.yaml").to_simulation_config()

    K = 240.0 / 1105.0
    src_segments = ((120, 0.0), (30, 2.0), (90, 0.0), (40, -2.5), (90, 0.0),
                    (25, 3.0), (80, 0.0), (30, -2.0), (600, 0.0))
    expected_segments = tuple(
        (round(d * K, 2), round(r / K, 2)) for d, r in src_segments
    )

    assert cfg.time.duration_s == 240.0
    assert cfg.target.initial_position_m == (6000.0, 3000.0, 500.0)
    assert cfg.target.velocity_mps == (-36.0, -21.0, 1.2)
    assert cfg.target.turn_segments == expected_segments
    assert cfg.interceptor.launch_position_m == (6655.8, 3382.4, 0.0)
    assert cfg.interceptor.heading_offset_deg == 25.0
    assert cfg.interceptor.launch_delay_s == 52.0


def test_adapter_rejects_drone_sim_style_interceptor():
    with pytest.raises(ValueError, match="drone_simulation-style"):
        load_world_scenario(SCENARIO_DIR / "default_tracking.yaml")


def test_adapter_reproduces_pr_scenario_dict():
    """The canonical molniya_ekf_maneuver.yaml must adapt to the exact same
    world config as the PR's original inline YAML (regression guard)."""
    original = _load_yaml(TG_SCENARIO_DIR / "molniya_ekf_maneuver.yaml")
    adapted = load_world_scenario(SCENARIO_DIR / "molniya_ekf_maneuver.yaml")

    assert adapted["seed"] == original["seed"]
    assert adapted["max_time_s"] == original["max_time_s"]
    assert adapted["hit_radius_m"] == original["hit_radius_m"]
    assert adapted["handover_range_m"] == original["handover_range_m"]
    assert adapted["start_phase"] == original["start_phase"]
    assert adapted["vision_env"] == original["vision_env"]
    assert adapted["interceptor"] == original["interceptor"]

    # Targets: canonical keys -> pos_ned/vel_ned, id, segments.
    assert len(adapted["targets"]) == len(original["targets"])
    for a, o in zip(adapted["targets"], original["targets"]):
        assert a["id"] == o["id"]
        assert a["pos_ned"] == o["pos_ned"]
        assert a["vel_ned"] == o["vel_ned"]
        assert a["wingspan_m"] == o["wingspan_m"]
        assert a["length_m"] == o["length_m"]
        assert [list(seg) for seg in a["turn_segments"]] == [
            list(seg) for seg in o.get("turn_segments", [])
        ]

    # Radar: every key of the original must appear with the same value;
    # the adapter may add radar_pos_ned (defaults to origin, same as world.py).
    radar_a, radar_o = adapted["radar"], original["radar"]
    for key, value in radar_o.items():
        assert radar_a[key] == value, f"radar.{key}: {radar_a.get(key)!r} != {value!r}"
    assert radar_a.get("radar_pos_ned", [0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


def test_adapter_converts_enu_scenario_to_ned():
    """ENU scenarios adapt to NED by frame-swapping every geometric vector."""
    doc = {
        "name": "enu_test",
        "frame": "ENU",
        "time": {"duration_s": 10.0, "dt_s": 0.1},
        "target": {
            "initial_position_m": [1000.0, 2000.0, 500.0],  # E, N, U
            "velocity_mps": [10.0, 20.0, 1.0],
        },
        "interceptor": {"pos_ned": [0.0, 0.0, 0.0], "cruise_speed_m_s": 100.0},
    }
    cfg = shared_to_world_cfg(doc)
    assert cfg["targets"][0]["pos_ned"] == [2000.0, 1000.0, -500.0]  # N, E, -U
    assert cfg["targets"][0]["vel_ned"] == [20.0, 10.0, -1.0]
    assert cfg["max_time_s"] == 10.0
    assert "frame" not in cfg
    assert "time" not in cfg


def test_invalid_scenario_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "name: x\nframe: WTF\n"
        "target:\n  initial_position_m: [1,2,3]\n  velocity_mps: [0,0,0]\n"
    )
    with pytest.raises(ScenarioError, match="frame"):
        load_scenario(bad)

    missing_time = tmp_path / "no_time.yaml"
    missing_time.write_text(
        "name: y\nframe: NED\n"
        "target:\n  initial_position_m: [1,2,3]\n  velocity_mps: [0,0,0]\n"
    )
    with pytest.raises(ScenarioError, match="time"):
        load_scenario(missing_time)
