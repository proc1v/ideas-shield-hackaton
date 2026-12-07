"""Shared, frame-annotated scenario files for drone_simulation & terminal_guidance.

Both packages used to define targets and radar parameters separately
(``config.py`` dataclasses here, ad-hoc YAML dicts in
``terminal_guidance/configs/scenarios/``), so the two stacks silently
drifted apart: different default process noise, different turn
integration order, no way to replay the same target flight through both.

This module defines ONE canonical scenario schema, annotated with its
coordinate frame, plus adapters to each stack's native configuration.
Conformance tests (``<repo root>/tests/``) pin the two implementations
to identical ground-truth trajectories and identical EKF output.

Canonical schema (YAML)
-----------------------
::

    name: my_scenario
    description: optional text
    frame: NED                 # frame of every geometric vector below; ENU or NED
    seed: 42

    time:
      duration_s: 45.0         # simulated span
      dt_s: 0.1                # ground-truth integration timestep

    target:                    # canonical single target (drone_simulation view)
      initial_position_m: [x, y, z]
      velocity_mps: [vx, vy, vz]
      turn_rate_deg_s: 0.0     # constant rate if no schedule given
      turn_segments: [[dur_s, rate_deg_s], ...]

    targets:                   # optional multi-target list (terminal_guidance)
      - id: 1
        initial_position_m: [x, y, z]
        velocity_mps: [vx, vy, vz]
        turn_segments: [[10.0, 0.0], [8.0, 1.2]]
        weave_amp_m_s: 0.0     # terminal_guidance extension (no drone_simulation
        weave_freq_hz: 0.0     #   counterpart; excluded from conformance tests)
        wingspan_m: 2.2
        length_m: 1.5

    radar:                     # canonical keys (see RADAR_KEY_MAP); stack-only
      position_m: [0.0, 0.0, 0.0]   #   keys pass through untouched
      update_rate_hz: 2.0
      max_range_m: 10000.0
      detection_probability: 0.9
      noise: {range_m: 5.0, azimuth_deg: 0.3, elevation_deg: 0.3, radial_velocity_mps: 0.5}
      bias: {range_m: 0.0, azimuth_deg: 0.0, elevation_deg: 0.0, radial_velocity_mps: 0.0}
      mode: spherical_ekf      # terminal_guidance: "spherical_ekf" | "cartesian"
      ekf_mode: ekf
      process_noise_psd: 0.05  # default aligned with KalmanConfig.process_noise_psd

    kalman: {mode: ekf, process_noise_psd: 0.05, initial_velocity_std_mps: 50.0}

    # Everything else (interceptor, vision_env, hit_radius_m, handover_range_m,
    # start_phase, ...) passes through untouched for the consuming stack.

Notes
-----
* ``interceptor:`` is stack-specific: drone_simulation-style entries carry
  ``speed_mps``/``launch_position_m``; terminal_guidance-style entries carry
  ``pos_ned``/``cruise_speed_m_s``. Each adapter accepts only its own shape.
* Frames: ENU = [East, North, Up]; NED = [North, East, Down]. The map is
  the exact self-inverse permutation ``[E, N, U] <-> [N, E, -U]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import copy

import yaml

FRAME_ENU = "ENU"
FRAME_NED = "NED"
_FRAMES = (FRAME_ENU, FRAME_NED)

_RADAR_NOISE_KEYS = ("range_m", "azimuth_deg", "elevation_deg", "radial_velocity_mps")


class ScenarioError(ValueError):
    """Raised when a shared scenario file is invalid."""


def enu_to_ned_vec(v: list[float] | tuple[float, float, float]) -> list[float]:
    """Convert an ENU vector [E, N, U] to NED [N, E, -U] (self-inverse)."""
    return [float(v[1]), float(v[0]), -float(v[2])]


# The map is its own inverse; keep an alias for readability at call sites.
ned_to_enu_vec = enu_to_ned_vec


def _swap_frame(value: Any) -> Any:
    """Frame-swap every 3-vector under the canonical keys, recursively."""
    vector_keys = ("initial_position_m", "velocity_mps", "position_m")
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key in vector_keys and isinstance(item, (list, tuple)) and len(item) == 3:
                out[key] = enu_to_ned_vec(item)
            else:
                out[key] = _swap_frame(item)
        return out
    if isinstance(value, list):
        return [_swap_frame(item) for item in value]
    return value


@dataclass(frozen=True)
class ScenarioFile:
    """A validated shared scenario document."""

    path: Path
    name: str
    description: str
    frame: str
    seed: int | None
    raw: dict

    def as_frame(self, frame: str) -> dict:
        """Return the canonical document with all vectors in ``frame``."""
        if frame not in _FRAMES:
            raise ScenarioError(f"unknown frame {frame!r}; expected one of {_FRAMES}")
        if frame == self.frame:
            return copy.deepcopy(self.raw)
        return _swap_frame(self.raw)

    # -- target views ------------------------------------------------------

    def target_list(self, frame: str) -> list[dict]:
        """Canonical per-target dicts (id + geometry) in the requested frame.

        A single ``target:`` section is promoted to a one-element list.
        """
        doc = self.as_frame(frame)
        targets = doc.get("targets") or []
        single = doc.get("target")
        if single:
            targets = [dict(single, id=1), *targets]
        out = []
        for i, tgt in enumerate(targets):
            entry = {
                "id": int(tgt.get("id", i + 1)),
                "initial_position_m": [float(x) for x in tgt["initial_position_m"]],
                "velocity_mps": [float(x) for x in tgt["velocity_mps"]],
                "turn_rate_deg_s": float(tgt.get("turn_rate_deg_s", 0.0)),
                "turn_segments": [
                    (float(seg[0]), float(seg[1])) for seg in tgt.get("turn_segments", ())
                ],
                "weave_amp_m_s": float(tgt.get("weave_amp_m_s", 0.0)),
                "weave_freq_hz": float(tgt.get("weave_freq_hz", 0.0)),
                "wingspan_m": float(tgt.get("wingspan_m", 2.2)),
                "length_m": float(tgt.get("length_m", 1.5)),
            }
            out.append(entry)
        return out

    @property
    def dt_s(self) -> float:
        return float(self.raw["time"]["dt_s"])

    @property
    def duration_s(self) -> float:
        return float(self.raw["time"]["duration_s"])

    # -- adapters ----------------------------------------------------------

    def to_simulation_config(self):
        """Build a ``config.SimulationConfig`` for drone_simulation (ENU).

        Uses ``target`` (or ``targets[0]``) as the tracked target. The
        ``interceptor:`` section is applied only when it is
        drone_simulation-style (``speed_mps`` present); terminal_guidance
        interceptor sections are ignored here.
        """
        import dataclasses

        from config import (
            KalmanConfig,
            MeasurementErrorConfig,
            RadarConfig,
            SimulationConfig,
            TargetConfig,
            TimeConfig,
        )

        doc = self.as_frame(FRAME_ENU)
        targets = self.target_list(FRAME_ENU)
        if not targets:
            raise ScenarioError(f"{self.path}: no target(s) defined")
        first = targets[0]

        time_cfg = TimeConfig(duration_s=self.duration_s, dt_s=self.dt_s)
        target_cfg = TargetConfig(
            initial_position_m=tuple(first["initial_position_m"]),
            velocity_mps=tuple(first["velocity_mps"]),
            turn_rate_deg_s=first["turn_rate_deg_s"],
            turn_segments=tuple(first["turn_segments"]),
        )

        radar_raw = doc.get("radar") or {}
        noise_raw = radar_raw.get("noise") or {}
        bias_raw = radar_raw.get("bias") or {}
        radar_cfg = RadarConfig(
            position_m=tuple(float(x) for x in radar_raw.get("position_m", (0.0, 0.0, 0.0))),
            update_rate_hz=float(radar_raw.get("update_rate_hz", 2.0)),
            max_range_m=float(radar_raw.get("max_range_m", 10_000.0)),
            detection_probability=float(radar_raw.get("detection_probability", 0.9)),
            noise=MeasurementErrorConfig(**{k: float(noise_raw[k]) for k in _RADAR_NOISE_KEYS if k in noise_raw}),
            bias=MeasurementErrorConfig(**{k: float(bias_raw[k]) for k in _RADAR_NOISE_KEYS if k in bias_raw}),
        )

        kalman_raw = doc.get("kalman") or {}
        kalman_cfg = KalmanConfig(
            mode=str(kalman_raw.get("mode", "ekf")),
            process_noise_psd=float(kalman_raw.get("process_noise_psd", 0.05)),
            initial_velocity_std_mps=float(kalman_raw.get("initial_velocity_std_mps", 50.0)),
        )

        cfg = SimulationConfig(
            seed=self.seed,
            time=time_cfg,
            target=target_cfg,
            radar=radar_cfg,
            kalman=kalman_cfg,
        )

        interceptor_raw = doc.get("interceptor") or {}
        if "speed_mps" in interceptor_raw:  # drone_simulation-style only
            from config import InterceptorConfig

            cfg = dataclasses.replace(
                cfg,
                interceptor=InterceptorConfig(
                    enabled=bool(interceptor_raw.get("enabled", True)),
                    launch_position_m=tuple(
                        float(x) for x in interceptor_raw.get("launch_position_m", (0.0, 0.0, 0.0))
                    ),
                    launch_delay_s=float(interceptor_raw.get("launch_delay_s", 0.0)),
                    speed_mps=float(interceptor_raw["speed_mps"]),
                    initial_heading=str(interceptor_raw.get("initial_heading", "lead")),
                    nav_constant=float(interceptor_raw.get("nav_constant", 4.0)),
                    max_lateral_accel_mps2=float(interceptor_raw.get("max_lateral_accel_mps2", 150.0)),
                    capture_radius_m=float(interceptor_raw.get("capture_radius_m", 25.0)),
                    heading_offset_deg=float(interceptor_raw.get("heading_offset_deg", 0.0)),
                    heading_offset_axis=str(interceptor_raw.get("heading_offset_axis", "lateral")),
                    guidance_source=str(interceptor_raw.get("guidance_source", "truth")),
                ),
            )
        return cfg


def load_scenario(path: str | Path) -> ScenarioFile:
    """Load and validate a shared scenario YAML file."""
    path = Path(path)
    if not path.is_file():
        raise ScenarioError(f"scenario file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ScenarioError(f"{path}: top-level YAML must be a mapping")

    frame = str(raw.get("frame", "")).upper()
    if frame not in _FRAMES:
        raise ScenarioError(
            f"{path}: 'frame' must be one of {_FRAMES} (got {raw.get('frame')!r})"
        )

    has_target = isinstance(raw.get("target"), dict)
    has_targets = isinstance(raw.get("targets"), list) and bool(raw["targets"])
    if not (has_target or has_targets):
        raise ScenarioError(f"{path}: define 'target:' and/or 'targets:'")

    for label, tgt in [("target", raw.get("target"))] + [
        ("targets", t) for t in (raw.get("targets") or [])
    ]:
        if tgt is None:
            continue
        for key in ("initial_position_m", "velocity_mps"):
            vec = tgt.get(key)
            if not (isinstance(vec, (list, tuple)) and len(vec) == 3):
                raise ScenarioError(f"{path}: {label}.{key} must be a 3-vector")

    time_raw = raw.get("time") or {}
    for key in ("duration_s", "dt_s"):
        value = time_raw.get(key)
        if value is None or float(value) <= 0.0:
            raise ScenarioError(f"{path}: time.{key} must be a positive number")

    segments = []
    for tgt in ([raw["target"]] if has_target else []) + list(raw.get("targets") or []):
        for seg in tgt.get("turn_segments", ()) or ():
            if not (isinstance(seg, (list, tuple)) and len(seg) == 2):
                raise ScenarioError(f"{path}: turn_segments entries must be [dur_s, rate_deg_s]")
            if float(seg[0]) <= 0:
                raise ScenarioError(f"{path}: turn segment durations must be positive")
            segments.append(seg)

    seed = raw.get("seed")
    return ScenarioFile(
        path=path,
        name=str(raw.get("name", path.stem)),
        description=str(raw.get("description", "")),
        frame=frame,
        seed=int(seed) if seed is not None else None,
        raw=raw,
    )
