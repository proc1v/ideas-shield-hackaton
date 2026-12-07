"""Adapter: shared frame-annotated scenarios -> terminal_guidance world config.

The canonical scenario schema lives in ``drone_simulation/scenario_io.py``
(single source of truth for target geometry, maneuvers, radar and frame
conventions). This module converts a canonical file into the
``scenario_cfg`` dict consumed by ``sim.world.run_simulation``, so both
stacks fly the exact same target trajectories.

Usage::

    from sim.scenario_adapter import load_world_scenario

    cfg = load_world_scenario("../drone_simulation/scenarios/molniya_ekf_maneuver.yaml")
    result = run_simulation(scenario_cfg=cfg)

Frame handling: ``run_simulation`` is NED-native, so ENU scenarios are
converted to NED here. Radar keys are translated from the canonical
schema (``update_rate_hz``, ``noise.*``, ``bias.*``, ``position_m``) into
the keys ``world.py`` / ``build_spherical_radar_from_cfg`` expect
(``update_hz``, ``sigma_*``, ``bias_*``, ``radar_pos_ned``). Stack-only
keys (``interceptor``, ``vision_env``, ``hit_radius_m``, ...) pass
through untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Make the sibling drone_simulation package importable (scenario_io is the
# canonical schema owner). Kept local so importing terminal_guidance never
# hard-requires the sibling checkout layout.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_DRONE_SIM_DIR = _REPO_ROOT / "drone_simulation"


def _ensure_scenario_io():
    if str(_DRONE_SIM_DIR) not in sys.path:
        if not _DRONE_SIM_DIR.is_dir():
            raise ImportError(
                "Shared scenarios require the sibling drone_simulation/ package "
                f"(looked for {_DRONE_SIM_DIR})"
            )
        sys.path.insert(0, str(_DRONE_SIM_DIR))
    try:
        import scenario_io  # noqa: PLC0415
    except ModuleNotFoundError as exc:  # e.g. pyyaml missing
        raise ImportError(
            f"Could not import scenario_io from {_DRONE_SIM_DIR}: {exc}"
        ) from exc
    return scenario_io


def _canonical_target_list(ned_doc: dict) -> list[dict]:
    """Per-target canonical dicts in NED from a converted document."""
    targets = ned_doc.get("targets") or []
    single = ned_doc.get("target")
    if single:
        targets = [dict(single, id=1), *targets]
    return targets


def _convert_radar(radar_raw: dict, kalman_raw: dict) -> dict:
    """Translate canonical radar/kalman keys into world.py's radar dict."""
    out: dict = {}
    mode = str(radar_raw.get("mode", "cartesian"))
    out["mode"] = mode

    if "update_rate_hz" in radar_raw:
        out["update_hz"] = float(radar_raw["update_rate_hz"])
    for key in ("max_range_m", "detection_probability"):
        if key in radar_raw:
            out[key] = radar_raw[key]

    if mode == "spherical_ekf":
        if "position_m" in radar_raw:
            out["radar_pos_ned"] = [float(x) for x in radar_raw["position_m"]]
        noise = radar_raw.get("noise") or {}
        bias = radar_raw.get("bias") or {}
        noise_map = {
            "range_m": "sigma_range_m",
            "azimuth_deg": "sigma_az_deg",
            "elevation_deg": "sigma_el_deg",
            "radial_velocity_mps": "sigma_rdot_mps",
        }
        bias_map = {
            "range_m": "bias_range_m",
            "azimuth_deg": "bias_az_deg",
            "elevation_deg": "bias_el_deg",
            "radial_velocity_mps": "bias_rdot_mps",
        }
        for mapping in (noise_map, bias_map):
            for src, dst in mapping.items():
                section = noise if mapping is noise_map else bias
                if src in section:
                    out[dst] = float(section[src])
    else:
        for key in ("sigma_pos_m", "sigma_alt_m", "sigma_vel_m_s"):
            if key in radar_raw:
                out[key] = float(radar_raw[key])

    # kalman section fills filter settings not already given in radar
    if "ekf_mode" not in out and "mode" in kalman_raw:
        out["ekf_mode"] = str(kalman_raw["mode"])
    if "process_noise_psd" not in out and "process_noise_psd" in kalman_raw:
        out["process_noise_psd"] = float(kalman_raw["process_noise_psd"])
    if "initial_velocity_std_mps" not in out and "initial_velocity_std_mps" in kalman_raw:
        out["initial_velocity_std_mps"] = float(kalman_raw["initial_velocity_std_mps"])
    if "min_updates_to_emit" in radar_raw:
        out["min_updates_to_emit"] = int(radar_raw["min_updates_to_emit"])
    return out


def shared_to_world_cfg(doc: dict[str, Any]) -> dict:
    """Convert a canonical (frame-annotated) scenario document to world.py cfg."""
    scenario_io = _ensure_scenario_io()

    frame = str(doc.get("frame", "NED")).upper()
    ned_doc = doc if frame == "NED" else scenario_io._swap_frame(doc)

    targets = _canonical_target_list(ned_doc)
    if not targets:
        raise ValueError("scenario has no target(s)")

    out: dict = {k: v for k, v in doc.items() if k not in ("target", "targets", "time", "frame")}

    tg_targets = []
    for tgt in targets:
        tg_targets.append(
            {
                "id": int(tgt.get("id", len(tg_targets) + 1)),
                "pos_ned": [float(x) for x in tgt["initial_position_m"]],
                "vel_ned": [float(x) for x in tgt["velocity_mps"]],
                "wingspan_m": float(tgt.get("wingspan_m", 2.2)),
                "length_m": float(tgt.get("length_m", 1.5)),
                "weave_amp_m_s": float(tgt.get("weave_amp_m_s", 0.0)),
                "weave_freq_hz": float(tgt.get("weave_freq_hz", 0.0)),
                "turn_rate_deg_s": float(tgt.get("turn_rate_deg_s", 0.0)),
                "turn_segments": [
                    [float(seg[0]), float(seg[1])] for seg in tgt.get("turn_segments", ())
                ],
            }
        )
    out["targets"] = tg_targets

    if "duration_s" in (doc.get("time") or {}):
        out.setdefault("max_time_s", float(doc["time"]["duration_s"]))

    if "radar" in doc:
        out["radar"] = _convert_radar(ned_doc.get("radar") or {}, doc.get("kalman") or {})

    interceptor = out.get("interceptor")
    if interceptor is not None and "speed_mps" in interceptor:
        raise ValueError(
            "scenario has a drone_simulation-style 'interceptor:' section; "
            "terminal_guidance needs 'pos_ned'/'cruise_speed_m_s' entries"
        )
    return out


def load_world_scenario(path: str | Path) -> dict:
    """Load a shared scenario YAML and return a run_simulation-ready cfg."""
    scenario_io = _ensure_scenario_io()
    scn = scenario_io.load_scenario(path)
    return shared_to_world_cfg(scn.raw)
