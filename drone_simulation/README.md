# 3D Drone Trajectory and Radar Simulation

A small, modular Python environment for studying drone kinematics, radar
measurements, Kalman-filter tracking, 3D elliptical geometry, and
proportional-navigation interception, all in a local **ENU** frame.

![Tail-chase 3D scene](output/chase_demo/scene_3d.png)

## Installation

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r drone_simulation/requirements.txt
```

## Running

```bash
python drone_simulation/main.py                    # run, save PNGs, open plot windows
python drone_simulation/main.py --no-show          # headless: only save PNGs
python drone_simulation/main.py --seed 7 --filter converted --output-dir /tmp/run7
python drone_simulation/main.py --no-show --offset 35 --sweep   # curved pursuit arc + sweep figure
python drone_simulation/main.py --no-show --chase --sweep       # tail-chase scenario
python drone_simulation/main.py --no-show --sites               # one scene per chase launch site
python drone_simulation/main.py --no-show --examples            # one scene per target trajectory example
python drone_simulation/main.py --no-show --salvo               # two-target salvo scene
python drone_simulation/main.py --no-show --multi               # Phase B multi-tracker on crossing transits
python drone_simulation/main.py --no-show --closed-loop         # Phase C closed-loop salvo
```

A **two-target salvo** (Phase A of the multi-target roadmap) ships as
`SALVO_CONFIG` (CLI: `--salvo`): two targets on parallel 150 km/h A-to-B
transits with dog-legs, each engaged by its own interceptor from a ground
site astern of its route, with staggered launches — all guided by the
radar + Kalman track (realistic mode). Each target runs its own radar +
KF chain; data association is bypassed by truth labels (the Phase A
simplification).

**Phase B** removes that simplification: `RadarSimulator.simulate_multi`
merges all targets' detections into one unlabelled stream, and
`estimation/multi_tracker.py::MultiTracker` maintains any number of tracks
over it — gated Mahalanobis association with global-nearest-neighbour
pairing, new-track creation from unassigned detections, and deletion after
`max_missed_scans` consecutive unmatched scans. Truth labels ride along
for evaluation only (per-target RMSE, swap counts). Run it on the
crossing-transits scenario (`CROSSING_TRANSITS`, CLI: `--multi`): two
150 km/h transits through the same point at the same time (~t = 124 s) —
2 tracks held, **0 swaps**, per-target RMSE ~8–12 m.

**Phase C** closes the loop: `simulation/salvo.py::run_closed_loop_salvo`
(CLI: `--closed-loop`, config: `CLOSED_LOOP_SALVO_CONFIG`) assigns each
interceptor to the target its site reaches fastest, guides it with the
target's radar + Kalman track, and — on a hit — kills the target: its
detections stop at the kill time and its track ends. The kill times are
iterated to a fixed point (typically 2 iterations) so the final chains,
tracks, and flights are mutually consistent. On the salvo scenario:
both targets killed (misses 4.2 m and 12.6 m track-guided), assignment
computed at t = 2.5 s.

Figures are written to `drone_simulation/output/` by default:

| File | Content |
|---|---|
| `scene_3d.png` | Radar, ground truth, noisy detections, KF estimate, interceptor flight with launch site and intercept point, ENU axes, legend, distance scale bar |
| `metrics.png` | Position, velocity, radar range, radial velocity, position error, velocity error, and (when the interceptor is enabled) interceptor-target range and commanded lateral acceleration versus time |
| `pursuit_sweep.png` | With `--sweep`: pursuit arcs for several heading offsets in 3D, and the nose-camera view angle to the target versus time |
| `launch_site_<name>.png` | With `--sites`: one 3D scene per named ground launch site from `CHASE_START_SITES` |
| `trajectory_<name>.png` | With `--examples`: one 3D scene per target-trajectory example from `TARGET_TURN_EXAMPLES` (straight + coordinated turns of increasing rate) |

To use the pipeline from Python:

```python
import sys; sys.path.insert(0, "drone_simulation")
from main import run
from config import DEFAULT_CONFIG
result = run(DEFAULT_CONFIG)          # truth, observations, track, errors, interceptor result
```

## Tests

```bash
cd drone_simulation
python -m pytest            # 136 tests, under 9 s
```

| Test file | Covers |
|---|---|
| `test_coordinates.py` | Cartesian → radar and radar → Cartesian (known values and round trips), radial-velocity sign, angle wrapping, analytic vs numeric Jacobians |
| `test_ellipse.py` | Horizontal, vertical and arbitrarily rotated ellipses: planarity, ellipse equation, axis directions, arc endpoints, input validation |
| `test_motion.py` | Constant-velocity propagation against the analytic `p0 + v·t`, transition matrix, interpolation; coordinated-turn geometry: speed and vertical-rate preservation, circle radius `v/ω`, loop closure, turn direction, zero-rate equivalence, validation |
| `test_radar.py` | Noise standard deviation and bias recovered statistically, detection probability, max-range gating, scan timing, seed determinism, angle ranges |
| `test_kalman.py` | Predict and update mechanics, convergence on noise-free data, accuracy against raw detections (both filter modes), Monte-Carlo NEES consistency, coasting through missed scans, azimuth wrap through North |
| `test_interceptor.py` | Analytic lead-intercept time, straight collision course (zero PN command), boresight launch pulling the lead, heading-offset pursuit arcs (lateral/vertical, sign mirror), tail-chase scenario (astern start, aligned final approach), turning-target intercept, trajectory-vs-analytic guidance equivalence, speed preservation, perpendicular commands, acceleration saturation, timeout and perigee termination, launch delay, determinism, invalid configs, pipeline toggles |
| `test_pursuit.py` | Nose-camera view angle: dead-ahead on a collision course, offset-induced off-axis start decaying onto the course, series ends when the target passes behind |

## Conventions

| Quantity | Convention |
|---|---|
| Frame | ENU: x = East, y = North, z = Up |
| Units | SI internally (m, s, m/s). User-facing angles are in degrees |
| State | `[x, y, z, vx, vy, vz]` |
| Azimuth | From **North (+y), clockwise** towards East. `az = atan2(dx, dy)`, in [0, 360) |
| Elevation | Above the horizontal plane. `el = atan2(dz, √(dx²+dy²))`, in [-90, 90] |
| Radial velocity | `ṙ = (Δp·Δv)/r`. **Positive = receding**, negative = approaching |
| Ellipse orientation | Intrinsic Z-Y-X Euler angles (yaw, pitch, roll). Positive yaw turns East towards North, which is the opposite sense to azimuth |

Inverse transform: `dx = r·cos(el)·sin(az)`, `dy = r·cos(el)·cos(az)`, `dz = r·sin(el)`.

## Configuration

Every scenario parameter is in [`config.py`](config.py) as frozen dataclasses,
each with a documented docstring. The mathematical modules contain no scenario
constants. To override a value:

```python
import dataclasses
from config import DEFAULT_CONFIG
cfg = dataclasses.replace(DEFAULT_CONFIG,
        radar=dataclasses.replace(DEFAULT_CONFIG.radar, detection_probability=0.6))
```

A ready-made **tail-chase** scenario ships as `CHASE_CONFIG` (CLI:
`--chase`): the interceptor launches from a ground site at (5000, 5200, 0) m
— astern of the target, along its direction of travel — with a 25 deg
heading offset, so it overtakes the target from behind (final approach
aligned with the target motion) instead of meeting it head-on. The low
closure rate keeps the target in view for a long, slow chase.

For an **A-to-B transit** target (non-linear path, no closed loops),
describe the manoeuvre schedule on `target.turn_segments` — each pair is
`(duration_s, turn_rate_deg_s)`, straight after the last pair. Launch the
interceptor from a ground site astern with a launch delay to get a
**tail chase** that overtakes the target along its route:

```python
cfg = dataclasses.replace(DEFAULT_CONFIG,
    time=dataclasses.replace(DEFAULT_CONFIG.time, duration_s=600.0),
    target=dataclasses.replace(DEFAULT_CONFIG.target,
        initial_position_m=(6000.0, 3000.0, 500.0),      # A
        velocity_mps=(-36.0, -21.0, 1.2),                # 150 km/h towards B
        turn_segments=((150, 0), (30, 2), (120, 0), (25, -3), (275, 0))),
    interceptor=dataclasses.replace(DEFAULT_CONFIG.interceptor,
        launch_position_m=(7727.0, 4008.0, 0.0),         # ground, astern of A
        heading_offset_deg=25.0,
        launch_delay_s=120.0))                           # fires mid-transit,
                                                         # catches the target
                                                         # after its dog-leg
```

| Section | Key parameters (default) |
|---|---|
| `seed` | `42`. The same seed reproduces the run exactly; `None` gives a random run |
| `time` | `duration_s=120`, `dt_s=0.1` |
| `target` | `initial_position_m=(3000, 3900, 600)` (about 4957 m range), `velocity_mps=(-25, -15, 1.5)`, `turn_rate_deg_s=0`, `turn_segments=()` (A-to-B manoeuvre schedule; non-empty overrides `turn_rate_deg_s`) |
| `radar` | `position_m=(0,0,0)`, `update_rate_hz=2`, `max_range_m=10000`, `detection_probability=0.9` |
| `radar.noise` | 1σ precision: range 5 m, az 0.3°, el 0.3°, ṙ 0.5 m/s |
| `radar.bias` | Systematic accuracy offsets, all 0 by default |
| `kalman` | `mode="ekf"` or `"converted"`, `process_noise_psd=0.05` m²/s³, `initial_velocity_std_mps=50`, `measurement_noise=None` (matched to the radar) |
| `interceptor` | `enabled=True`, `launch_position_m=(0,0,0)`, `launch_delay_s=0`, `speed_mps=150`, `initial_heading="lead"` or `"target"`, `nav_constant=4`, `max_lateral_accel_mps2=150` (≈15 g), `guidance_dt_s=0.01`, `max_flight_time_s=120`, `capture_radius_m=25`, `heading_offset_deg=0`, `heading_offset_axis="lateral"` or `"vertical"`, `guidance_source="truth"` or `"track"` |
| `ellipse` | centre, `semi_major_m`, `semi_minor_m`, `yaw/pitch/roll_deg`, `start_deg`, `end_deg`, `num_points` |
| `visualization` | `output_dir`, `show`, `dpi`, `scale_bar_m` (`None` = automatic) |

## Shared scenario files (cross-stack)

`scenario_io.py` defines the canonical, frame-annotated scenario schema
shared with `terminal_guidance` (explicit `frame: ENU|NED`). The
ready-made files in [`scenarios/`](scenarios/) — `default_tracking`,
`slalom_chase`, and the five `molniya_*` intercept scenarios — fly the
**same target trajectories in both packages**, and the repo-root
conformance tests (`pytest tests/ -v` from the repository root) keep them
locked together:

```python
import sys; sys.path.insert(0, "drone_simulation")
from scenario_io import load_scenario

cfg = load_scenario("drone_simulation/scenarios/slalom_chase.yaml").to_simulation_config()
result = run(cfg)                        # identical target flight as terminal_guidance
```

## Architecture

```
drone_simulation/
├── main.py                  pipeline: run() → summarize() → save_plots()
├── config.py                all parameters (dataclasses)
├── scenario_io.py           shared frame-annotated scenario schema + adapters
├── scenarios/               canonical shared scenario YAMLs (both packages)
├── models/
│   ├── state.py             TargetState, Trajectory, CV transition matrix F(dt)
│   └── radar_measurement.py RadarMeasurement, RadarObservation (truth + noisy)
├── simulation/
│   ├── target_motion.py     discrete-time constant-velocity propagation
│   ├── radar_simulator.py   scans, noise, bias, missed detections, max range
│   └── interceptor.py       pure-PN guidance, engagement, InterceptorResult
├── estimation/
│   ├── kalman_filter.py     KalmanFilter (linear/EKF), RadarTracker
│   └── evaluation.py        errors against truth, RMSE, NEES
├── geometry/
│   ├── coordinates.py       ENU ↔ spherical, radial velocity, Jacobians
│   └── ellipse.py           Ellipse3D, rotation helpers, arc generator
├── visualization/
│   ├── style.py             fixed colour and marker per role
│   ├── plot_3d.py           3D scene
│   ├── plot_metrics.py      2D time series
│   └── plot_pursuit.py      heading-offset sweep, nose-camera view angle
└── tests/
```

`geometry/` depends only on NumPy and SciPy, so it can be reused on its own.

## Models

A full mathematical walkthrough of the interceptor guidance and the
pursuit-trajectory construction (LOS kinematics, PPN law, lead solution,
heading-offset arcs, chase geometry, view angle) lives in
[`docs/pursuit_trajectories.md`](docs/pursuit_trajectories.md). For
**manoeuvring (non-linear) targets** — constant turns and A-to-B
schedules, with the demo gallery and measured tracker-lag results — see
[`docs/non_linear_targets.md`](docs/non_linear_targets.md).

**Target.** A discrete constant-velocity model `x[k+1] = F(dt)·x[k]` with no
process noise, which gives an exact straight line. Two manoeuvre options:
`turn_rate_deg_s` > 0 rotates the horizontal velocity continuously
(coordinated turn on a circle of radius `speed / turn_rate`), while
`turn_segments` = `((duration_s, turn_rate_deg_s), ...)` flies a schedule
of straight stretches and arcs from A to B — a realistic transit with
S-turns or dog-legs that makes forward progress and never closes a loop.

**Radar.** A stationary radar scans at `t0 + k/f`. Ground truth at each scan
time is interpolated from the trajectory, which is exact for constant-velocity
motion. Each channel is `measured = truth + bias + N(0, σ²)`. Azimuth is
wrapped to [0, 360), elevation is clipped to ±90°, and range is clipped to
≥ 0. A detection requires `range ≤ max_range` and a Bernoulli(Pd) draw. All
random numbers are drawn from one seeded generator in a fixed order.

**Kalman filter.** Uses a constant-velocity state with continuous white-noise
acceleration process noise:
`Q_axis = q·[[dt³/3, dt²/2], [dt²/2, dt]]`. The covariance update uses the
Joseph form.

* `converted`: (r, az, el) is converted to an ENU position. The filter is a
  linear KF with `H = [I 0]` and `R = J·diag(σr², σaz², σel²)·Jᵀ`, computed
  for each measurement. Radial velocity is not used.
* `ekf`: an extended KF on `h(x) = (r, az, el, ṙ)` with an analytic Jacobian.
  The azimuth innovation is wrapped to [-π, π).

The track starts from the first detection, using its converted position and
zero velocity with a large velocity variance. Scans with no detection are
coasted, meaning only the prediction step runs.

**Interceptor.** Pure proportional navigation (PPN) against the exact
constant-velocity ground truth. The LOS rate ``omega = (r x v_rel)/(r·r)``
drives ``a_cmd = N·(omega x v)``, which is perpendicular to the interceptor
velocity by construction, so flight speed is constant; the command saturates
at ``max_lateral_accel_mps2``. With ``initial_heading="lead"`` the launch
aims at the analytic lead point of the target — a collision course on which
the LOS does not rotate, the command is zero and the flight is a straight
line into the intercept point. ``"target"`` boresights the target at launch
and PN must pull the lead itself, producing the classic PN curvature. The
engagement ends at closest approach (range stops decreasing, perigee
passage) or at ``max_flight_time_s``; a closest approach within
``capture_radius_m`` counts as a hit. By default guidance reads the
**true** target state at every step (``guidance_source="truth"``, ideal
data link), so reported miss distances are best-case. Setting
``guidance_source="track"`` makes the simulation end-to-end: guidance
consumes the radar + Kalman-track estimates instead — causal, scan-rate
states predicted forward between updates — so radar noise and filter lag
reach the miss distance. Measured on the default scenario this degrades
the miss from 0.60 m to 8.3 m; on a manoeuvring target it grows to ~35 m
and fails the 25 m capture radius — the realistic-mode headline result. A
non-zero ``heading_offset_deg`` rotates the launch heading away from the
aim direction, so PN bends the straight collision course into a
parabola-like pursuit arc (bow up to ~1.3 km for a 90 deg offset in the
default scenario) that keeps the target at varying aspect angles - useful
for camera work along the flight.

### Assumptions and limitations

* The target is assumed to move at nearly constant velocity. A manoeuvre is
  absorbed only through `q`, so a small `q` makes the track lag.
* Noise is assumed to be zero-mean, white, Gaussian and independent between
  channels. **The filter does not estimate radar bias**, so a non-zero bias
  becomes an uncorrected track error.
* Both modes linearise a nonlinear sensor. At long range with large angular
  noise, the true uncertainty becomes curved (a "banana" shape) and the filter
  becomes overconfident. Converted measurements are not debiased.
* Azimuth is singular directly above the radar, where the Jacobian is
  regularised.
* The filter handles a single target, assumes perfect data association, and
  models no clutter or false alarms. The radar is assumed stationary.
* The first few seconds after initialisation are a transient period. The
  RMSE figures below exclude the first 10 s.

## Example results

Default configuration, seed 42 (`python drone_simulation/main.py --no-show`):

```
radar scans / detections : 241 / 219 (90.9 %)
initial / final range    : 4956.8 m / 2240.2 m
raw detection pos RMSE   : 26.24 m
KF position RMSE (t>10s): 7.55 m
KF velocity RMSE (t>10s): 0.995 m/s
final position error     : 2.76 m
final velocity estimate  : [-25.21 -14.78   1.28] m/s (true [-25.  -15.    1.5])
mean NEES (6 dof, t>10s): 3.67  (ideal ~6)
interceptor              : PN N=4, 150 m/s from (0.0, 0.0, 0.0) m
engagement               : hit at t = 28.12 s, miss 0.60 m, peak |a| 0.0/150 m/s^2
```

With `--filter converted`, position RMSE is 7.65 m and velocity RMSE is
1.01 m/s. The EKF is slightly better because it also uses radial velocity.
Both filters cut position error by about 3.5× compared with raw detections.
A mean NEES below 6 means the filter is slightly conservative for this
scenario. The filter therefore reports somewhat more uncertainty than its
actual error, which is the safer direction to err in.

![Metrics](output/metrics.png)
