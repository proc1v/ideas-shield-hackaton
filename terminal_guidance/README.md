# Autonomous Optical Terminal Guidance & Tailsitter Intercept (`terminal_guidance`)

Full closed-loop **6-DoF & ArduPlane QuadPlane Tailsitter SITL** simulation stack for autonomous ground launch, radar/EKF echelon climb, **1.0 km optical handover**, and **True Proportional Navigation (PN)** terminal interception of Molniya-class UAVs (`2.2 × 1.5 m`, up to `200 km/h`, `400–1000 m` altitude).

Integrated directly with `drone_simulation/` (`proc1v/ideas-shield-hackaton`) ENU spherical radar, 6-state EKF / Converted KF, and maneuvering target dynamics.

---

## Architecture & Pipeline

```text
drone_simulation/ (ENU Spherical Radar + EKF/Converted KF + Maneuvering Target)
        │  (r, az, el, r_dot) -> 6-state CV EKF -> enu_to_ned()
        ▼
onboard/radar_ekf.py ──▶ RadarTrack(pos_ned, vel_ned)
        │
        ▼
onboard/mission_fsm.py (EolkaMissionFSM)
  ├── STANDBY_RADAR ──▶ Ground wait until >= 2 EKF updates & PIP geometry valid
  ├── VERTICAL_LAUNCH / TRANSITION_MIDCOURSE ──▶ Radar echelon climb + tailsitter pitch-over
  ├── OPTICAL_HANDOVER (range <= 1000.0 m) ──▶ Detector ON, radar ROI cued projection
  └── TERMINAL_OPTICAL_PN ──▶ OpticalTracker lock -> LOS rate + complementary IMU/aero observer -> 3D True PN
        │
        ▼
onboard/guidance/pn_guidance.py (TailsitterController)
  ├── arducopter_90deg: pitch-down -90°, body Roll <-> Yaw axis swap
  └── arduplane_tailsitter: Q_TAILSIT_ENABLE=2 (QHOVER -> GUIDED -> QACRO via MAVLink)
```

---

## Key Modules

| Module | Role |
|---|---|
| `onboard/radar_ekf.py` | ENU<->NED bridge, spherical `(r, az, el, r_dot)` radar noise/dropout model, 6-state EKF & Converted KF (`SphericalKalmanFilter`, `SphericalRadarEKFSimulator`, `build_spherical_radar_from_cfg`). Conformance with `drone_simulation`'s tracker is pinned by the repo-root tests. |
| `onboard/mission_fsm.py` | Full autonomy state machine (`STANDBY_RADAR` -> `VERTICAL_LAUNCH` -> `TRANSITION_MIDCOURSE` -> `OPTICAL_HANDOVER <= 1000 m` -> `TERMINAL_OPTICAL_PN`), complementary velocity-direction observer `_v_hat_obs` eliminating GPS EKF lag, PIP launch trigger (`onboard/pip_solver.py`). |
| `onboard/guidance/pn_guidance.py` | 3D True PN (` compute_pn_accel`) + `TailsitterController` handling both `arducopter_90deg` and real `arduplane_tailsitter` (`Q_TAILSIT_ENABLE=2`), AoA-aware FoV bias clamp, and 90° tailsitter frame swap (`onboard/frames.py`). |
| `onboard/vision/` | Pluggable `BaseTargetDetector` (`ContrastSmallTargetDetector`), `BaseTargetTracker` (`OpticalTracker`), and dynamic loader `load_plugin("pkg.mod:ClassName")` (`custom_template.py`). |
| `sim/world.py`, `sim/target_sim.py`, `sim/camera_renderer.py` | 60 FPS InfiRay `640×512` `9.1 mm` nose-camera synthetic renderer + HUD, 6-DoF physics (`eolka_physics.py`), coordinated-turn / `turn_segments` & weave target dynamics. |
| `eval/live_drone_view.py` | Interactive OpenCV drone nose-camera viewer (`--backend fast|arduplane`, `--radar-mode spherical_ekf|cartesian`, `--detector`, `--tracker`, `--handover-range 1000.0`). |
| `eval/run_arduplane_sitl.py` | Real `ArduPlane` SITL Docker runner (`500 Hz` JSON physics `sim/p1sun_json_sitl.py` + `onboard/mavlink_bridge.py`). |
| `eval/generate_showcase_videos.py` | Generates 5 `1280×720` 60 FPS cockpit videos with `3.5×` target zoom PiP, top-down tactical map, and echelon altitude profile. |

---

## Shared Scenarios (cross-stack)

The canonical scenario files live in [`../drone_simulation/scenarios/`](../drone_simulation/scenarios/) —
one schema, explicit `frame: ENU|NED`, used by both stacks so they fly the
**same trajectories**. Load them here via the adapter:

```bash
PYTHONPATH=. python -m eval.run_scenario \
  --config ../drone_simulation/scenarios/molniya_ekf_maneuver.yaml
```

`sim/scenario_adapter.py` converts the canonical document into the world
config (frame swap + radar key translation; stack-only keys such as
`interceptor`, `vision_env`, `hit_radius_m` pass through). From Python:

```python
from sim.scenario_adapter import load_world_scenario
from sim.world import run_simulation

cfg = load_world_scenario("../drone_simulation/scenarios/molniya_ekf_maneuver.yaml")
result = run_simulation(scenario_cfg=cfg)
```

The inline YAMLs in `configs/scenarios/` remain supported as-is. The
repo-root conformance tests (`pytest tests/ -v` from the repository root)
pin ground-truth trajectories and EKF estimates to be identical to
`drone_simulation` for every shared scenario.

---

## Pluggable Detector / Tracker API

Custom vision algorithms (YOLO, RT-DETR, CSRT, SiamFC, etc.) plug directly into the closed loop without touching guidance or simulation code:

1. Subclass `BaseTargetDetector` (`onboard/vision/detector.py`) or `BaseTargetTracker` (`onboard/vision/tracker.py`) — see `onboard/vision/custom_template.py` (`ExampleCustomDetector`, `ExampleCustomTracker`).
2. Run interactively or headless:
```bash
PYTHONPATH=. python -m eval.live_drone_view \
  --backend fast \
  --scenario configs/scenarios/molniya_ekf_maneuver.yaml \
  --radar-mode spherical_ekf \
  --detector your_pkg.detector:YourDetector \
  --tracker your_pkg.tracker:YourTracker \
  --handover-range 1000.0
```
Hotkeys in live view: `[Space]` Pause/Resume, `[N]` Step frame, `[H]` Toggle HUD, `[Q/Esc]` Quit.

---

## Verified Benchmark Results

- **Unit & Integration Test Suite (`pytest tests/ -v`)**: **24 / 24 passed** (`test_frames`, `test_los_pn`, `test_pip_solver`, `test_vision`, `test_e2e_intercept`, `test_arduplane_upgrades`, `test_drone_view_plugins`, `test_teammate_ekf_integration`).
- **Showcase Closed-Loop Intercepts (`eval/generate_showcase_videos.py`, `spherical_ekf` + `1.0 km` optical handover)**:
  - `#01` **EKF + S-Turn Maneuvering Molniya**: `HIT` (`CPA = 0.461 m`, handover `993.9 m`, lock `99.3%`, max `376.5 km/h`)
  - `#02` **475 km/h High-Speed Dash vs 200 km/h Molniya + Crosswind**: `HIT` (`CPA = 0.133 m`, handover `993.8 m`, lock `99.2%`, max `486.2 km/h`)
  - `#03` **Multi-Target (2 Simultaneous Molniya UAVs)**: `HIT` (`CPA = 0.868 m`, handover `995.3 m`, lock `99.3%`, max `387.6 km/h`)
  - `#04` **RPi5 Stress (`50 ms` latency + `10%` frame drop + `3.5 m/s` weave)**: `HIT` (`CPA = 1.211 m`, handover `994.1 m`, lock `99.3%`, max `376.3 km/h`)
  - `#05` **Real ArduPlane QuadPlane Tailsitter SITL + Spherical EKF**: `CPA = 1.521 m` (`QHOVER -> GUIDED -> QACRO`, handover `996.3 m`, lock `93.4%`, max `366.7 km/h`)
- **Real ArduPlane SITL 10-Run Monte Carlo (`eval/monte_carlo_arduplane.py`, 458–873 m alt, 122–191 km/h)**: `10/10` echelon & optical handover (`93.4–99.4%` lock), `3/10` hits (`0.79 m`, `0.99 m`, `1.46 m`), median CPA `3.78 m`, p90 CPA `5.79 m`.
- **P1-SUN 20-Run Stress Monte Carlo (`eval/monte_carlo_p1sun.py`, 50 ms delay + 10% dropout)**: `16/20 (80%)` hits (`CPA <= 1.5 m`), median CPA `1.153 m`, mean lock `88.9%`.

---

## Quickstart

```bash
cd terminal_guidance
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Run full test suite
PYTHONPATH=. pytest tests/ -v

# 2. Launch interactive nose-camera view with Spherical EKF + maneuvering Molniya
PYTHONPATH=. python -m eval.live_drone_view \
  --backend fast \
  --scenario configs/scenarios/molniya_ekf_maneuver.yaml \
  --radar-mode spherical_ekf

# 3. Generate 5 HD cockpit showcase videos (requires ffmpeg)
PYTHONPATH=. python -m eval.generate_showcase_videos

# 4. Build & run with real ArduPlane QuadPlane Tailsitter SITL (Docker)
docker build -f docker/Dockerfile.arduplane -t eolka-arduplane-sitl .
PYTHONPATH=. python -m eval.live_drone_view \
  --backend arduplane \
  --radar-mode spherical_ekf \
  --speedup 2 --alt 646 --tgt-speed-kmh 146 --cross-deg 86
```
