# Case: Interceptor Guidance — Technical Report

**Project:** `ideas-shield-hackaton` — autonomous drone-interception simulation & guidance stack
**Audit scope:** read-only review of repository structure, Git history, branches, and pull requests (snapshot: `main` @ `6e0fafd`, 2026-12-07)
**Codebase:** ~13,400 LOC of Python/YAML across 76 tracked Python modules, 186 automated tests, built over two working days (2026-12-06 → 2026-12-07) by a 2-person core team across 4 merged pull requests.

---

## Executive Summary

The codebase is a **complete, testable simulation of a drone-vs-drone interception kill chain**: a radar/EKF tracking stage hands a maneuvering target over to a cheap autonomous interceptor that finishes the engagement with optical (thermal-camera) terminal homing.

It is two cooperating simulators plus one onboard software stack:

1. **`drone_simulation/`** — the *tactical tracking* simulator (ENU frame, batch/scientific style): maneuvering target trajectories, a noisy spherical radar, an Extended/Converted Kalman filter with statistical consistency checks, and a proportional-navigation interceptor. Now includes multi-target salvo, a gated GNN multi-tracker, and closed-loop salvo engagements.
2. **`terminal_guidance/`** — the *onboard guidance* stack (NED frame, real-time style): 500 Hz 6-DoF tailsitter physics, a mission state machine (radar midcourse → optical handover at ≤1 km → true proportional-navigation terminal homing), a synthetic thermal nose-camera, pluggable vision, and — critically — a **closed loop against the real ArduPilot flight stack** (ArduPlane tailsitter SITL in Docker, MAVLink, `QHOVER → GUIDED → QACRO`).
3. **A cross-stack conformance suite** (repo-root tests) that mathematically pins the duplicated radar/EKF/motion implementations of both packages to identical outputs, so they cannot silently drift.

Verified end-to-end results in-repo: terminal-phase hit rates of 80 % under stress (RPi5-style lag/dropout) with median miss distance ~1.2 m at interceptor speeds of 300–490 km/h, optical lock rates of 93–99 %, and 10/10 radar-to-optical handovers against real ArduPlane SITL.

**Status:** the simulation and algorithm layer is substantially complete and validated; hardware-in-the-loop and real flight validation, trained vision models, and multi-sensor realism are the main open areas.

---

## 1. Proposed Use Case

**Low-cost autonomous hard-kill interception of hostile small UAVs** (FPV drones, loitering munitions, recon quadplanes) defending a fixed or mobile asset.

The operational concept the code models:

1. A ground radar detects and tracks an incoming drone at 2–4 Hz with realistic noise (5 m range, 0.3° angles).
2. A launch decision is made from the **track** (not truth) using a Predicted-Intercept-Point solver.
3. A ~3 kg expendable interceptor airframe launches vertically, climbs on radar guidance ("echelon"), and hands over to its onboard thermal camera at ≤1 km.
4. Terminal homing is fully autonomous: optical detection → gyro-derotated line-of-sight estimation → true proportional navigation → intercept at 300–500 km/h.

The deliberate design point — **cheap interceptor beats expensive threat** — matches the dominant economics of counter-UAS since 2022–2024: hostile FPV drones cost hundreds to low thousands of dollars, while most kinetic countermeasures cost orders of magnitude more per engagement. The project targets the guidance *software* for such an interceptor, using only commodity sensing (one radar, one uncooled thermal camera, a Raspberry-Pi-class flight computer, ArduPilot autopilot).

---

## 2. Problem Being Addressed

**The engineering problem:** hitting a moving, maneuvering target with a vehicle that has (a) no GPS access to the target, (b) a slow, noisy radar as the only midcourse sensor, (c) a narrow-FOV camera as the only terminal sensor, and (d) an airframe whose flight controller is a generic hobbyist autopilot not designed for missiles.

Sub-problems explicitly solved in the repo:

| Sub-problem | Why it is hard |
|---|---|
| Tracking maneuvering targets through noisy scans | A constant-velocity Kalman filter lags turns; process noise must trade smoothness vs responsiveness |
| Launch timing from a lagging track | The track lags the target; launching on bearing alone wastes the engagement — need PIP solving on track velocity |
| Radar → camera handover | The target must be inside a 22.9° half-FOV thermal camera at ~1 km while both vehicles move at closing speeds of 100+ m/s |
| Guidance under sensor degradation | Terminal phase must survive camera latency, dropped detections, and weaving targets, with no radar at all |
| Airframe control coupling | A tailsitter in cruise is a plane; on launch it is a copter — the guidance must map inertial commands through the firmware's axis conventions (two different ones: ArduCopter 90° swap and ArduPlane tailsitter) |
| Sim-to-real credibility | Pure-Python sims prove algorithms but not integration; real flight stacks prove integration but not algorithms — the repo models both and keeps them mathematically consistent |

The measured gap that motivates the terminal-guidance stack (from the repo's own documentation): with guidance fed by radar + Kalman track only, miss distance on a maneuvering target grows to **~35 m — beyond the 25 m capture radius** — i.e., midcourse tracking alone is *insufficient*; a terminal optical stage is required. That single measured number is the project's core argument.

---

## 3. Proposed Solution

### 3.1 Two-stage guidance architecture

```
                 ┌──────────────────────── ground segment ───────────────────────┐
 target ──► radar(2-4 Hz, noise/bias/Pd) ──► EKF / Converted-KF ──► track ──► PIP solver
                 └───────────────┬───────────────────────────────────────────────┘
                                 │ track + PIP @ launch          ▲ echelon climb
                                 ▼                               │ (radar/EKF)
     VERTICAL_LAUNCH ──► TRANSITION_MIDCOURSE ──► OPTICAL_HANDOVER (≤ 1 km)
                                                             │ radar cue → ROI
                                                             ▼
                                       TERMINAL_OPTICAL_PN  (radar OFF)
        thermal camera ──► detector ──► gyro-aided tracker (3-of-5) ──► LOS estimator
                                             ──► true 3D PN + FOV bias ──► BTT / rate cmds
                                             ──► ArduPilot (SITL or flight HW)
```

### 3.2 The three components

**A. `drone_simulation/` — tracking & engagement laboratory (ENU, deterministic, publication-grade)**

- Target motion: constant velocity, coordinated turns, multi-segment A-to-B schedules (slalom), multi-target scenarios.
- Radar: noise + systematic bias per channel, detection probability, max-range gating, seeded determinism.
- Estimation: 6-state CV EKF and Converted-Measurement KF, Joseph-form covariance updates, azimuth wrap handling, coasting through missed scans; **NEES statistical consistency** validation; measured RMSE improvement 26.2 m (raw detections) → 7.55 m (filter), velocity to 0.995 m/s.
- Interceptor: pure PN point-mass with launch-delay, heading-offset pursuit arcs, `truth` vs `track` guidance-source modes (the experiment that quantifies the 0.60 m → 8.3 m → ~35 m miss degradation).
- Multi-target (merged Dec 7): Phase A salvo (paired interceptors, per-target chains), Phase B merged radar stream + **gated GNN data association** multi-tracker + improved track initiation (radial-velocity seeding), Phase C closed-loop salvo with target assignment and track termination on kill.
- Two written math walkthroughs (`docs/pursuit_trajectories.md`, `docs/non_linear_targets.md`) documenting engagement geometry, PPN derivation, lead solution, and tail-chase construction.

**B. `terminal_guidance/` — onboard guidance stack (NED, real-time, integration-grade)**

- 500 Hz sub-stepped 6-DoF tailsitter physics (actuator lags, aero normal-force model, thrust rolloff, IMU noise), wrapped in an ArduCopter `SET_ATTITUDE_TARGET` emulator.
- Mission FSM: `STANDBY_RADAR → VERTICAL_LAUNCH → TRANSITION_MIDCOURSE → OPTICAL_HANDOVER (≤1 km) → TERMINAL_OPTICAL_PN`, with a velocity-direction observer that cancels GPS-lag during terminal intercept.
- Spherical radar + 6-state EKF bridge (ENU↔NED) with missed-scan coasting and warm-up gating.
- Terminal vision: synthetic InfiRay 640×512 thermal renderer (clouds, noise) → contrast/small-target detector → gyro-aided constant-velocity pixel tracker with M-of-N (3-of-5) confirmation and ROI gating → strapdown LOS estimator with IMU derotation and camera-latency compensation → **true 3D PN** (`N·Vc·ω×r̂`) with FOV-keeping bias and bank-to-turn conversion for ArduPlane.
- **Real ArduPlane integration**: Dockerized ArduPilot SITL (QuadPlane tailsitter, `Q_TAILSIT_ENABLE=2`) driven over MAVLink, with 500 Hz JSON physics bridging; mode sequencing `QHOVER → GUIDED → QACRO`.
- Monte Carlo harnesses (fast-sim, P1-SUN stress, ArduPlane) and an HD cockpit-video generator for demonstrations.

**C. Cross-stack guarantees**

- Shared, frame-annotated scenario YAML schema (`drone_simulation/scenario_io.py` + `scenarios/`) consumed by both stacks via adapters.
- Conformance tests asserting, to 1e-9 tolerance, that both packages produce **identical ground-truth trajectories and identical EKF estimates** for the same scenario/measurement stream — already proven once: it caught a tracker-initiation change in PR #3 before it could silently diverge.

### 3.3 What makes the approach distinct

- **Honest sensor modeling for the onboard stack**: the closed loop feeds only noisy, delayed telemetry and delayed camera frames — never ground truth — and hit/miss is scored by continuous closest-approach against truth.
- **Cost-realistic sensor choices**: single 2 Hz radar + one uncooled thermal camera + RPi5-class compute, with explicit stress modeling of 50 ms latency and 10 % detection dropout.
- **Real autopilot in the loop** at the guidance-integration level (MAVLink + ArduPilot SITL), not just a perfect-controller abstraction.

---

## 4. Development Demonstration / Concept

### 4.1 Implemented vs incomplete

| Area | Status | Notes |
|---|---|---|
| Radar measurement model (noise/bias/Pd/range gate) | ✅ Complete | deterministic seeds; both stacks |
| EKF / Converted-KF single-target tracking | ✅ Complete | Joseph form, NEES-validated |
| Multi-target tracking (gated GNN association) | ✅ Complete (drone_simulation) | `terminal_guidance` still uses truth-keyed tracks (known simplification) |
| Maneuvering target models (turns, slalom, weave) | ✅ Complete | weave is terminal_guidance-only extension |
| PN interceptor (point-mass, truth & track guidance) | ✅ Complete | incl. salvo assignment & kills (Phase C) |
| 6-DoF tailsitter physics + ArduCopter emulation | ✅ Complete | simplified aero (see gaps) |
| Mission FSM incl. optical handover ≤ 1 km | ✅ Complete | `ABORT`/`IMPACT` states defined but not yet exercised |
| Terminal optical PN + LOS estimation | ✅ Complete | latency-compensated, gyro-derotated |
| Synthetic thermal camera + detector/tracker | ✅ Functional | hand-crafted detector; **trained thermal vision model not yet present** (plugin API ready, Hailo path stubbed) |
| Real ArduPlane SITL closed loop | ✅ Working demo | nondeterministic (wall-clock UDP physics), Docker build instructions have a known path bug |
| Monte Carlo + showcase video generation | ✅ Complete | deterministic for fast-sim runs |
| Cross-stack scenario sharing + conformance CI | ✅ Complete | 26 tests, proved its value on PR #3 |
| Hardware-in-the-loop / real flight validation | ❌ Not started | SITL only; no flight data in repo |
| Multi-radar / multi-sensor fusion, EW environments | ❌ Not started | single-site radar; no clutter/false alarms |
| Weather (gusts), thermal signature physics | ⚠️ Minimal | constant wind; simple noise/cloud renderer |

### 4.2 Verified numbers (from the repo's own runs and tests)

| Experiment | Result |
|---|---|
| Tracker accuracy (default scenario, seed 42) | raw detections 26.24 m RMSE → filtered **7.55 m** (3.5×), velocity **0.995 m/s**, NEES 3.67 (well-calibrated) |
| Guidance degradation experiment | miss 0.60 m (truth-guided) → 8.3 m (track-guided) → **~35 m on maneuvering target** — exceeds 25 m capture; motivates terminal optical stage |
| Full closed-loop intercept (ground → echelon → handover → optical PN) | HIT, CPA 0.13–1.5 m across 5 showcase scenarios, speeds up to ~486 km/h, handover at 993–996 m, lock 93–99 % |
| P1-SUN stress Monte Carlo (50 ms lag + 10 % dropout + weaving target, 20 runs) | **16/20 hits (80 %)**, median CPA 1.15 m |
| Real ArduPlane SITL Monte Carlo (10 runs) | 10/10 echelon & handover, 3/10 hits, median CPA 3.78 m — honest about the integration gap |
| Test coverage | 186 tests: drone_simulation 136, terminal_guidance 24, cross-stack conformance 26 — all green on `main` |

### 4.3 Demonstrable artifacts

- Deterministic scenario runs (fixed seeds) with saved 3D scenes, telemetry plots, and HD cockpit videos (nose-camera HUD, 3.5× zoom PiP, tactical map).
- One-command demo paths: `python -m eval.run_scenario --config drone_simulation/scenarios/molniya_ekf_maneuver.yaml`, live interactive viewer, Monte Carlo scripts.
- Development velocity as evidence of a working process: 4 PRs merged in 2 days, each with a green test gate; the conformance suite intercepted a semantic tracker change (PR #3) on the day it was introduced.

---

## 5. Competitors and Comparable Solutions

*(Market landscape as commonly understood in the counter-UAS domain; qualitative, for positioning — not an exhaustive market survey.)*

### 5.1 Operational counter-UAS systems (the "competition" in the field)

| System | Type | Interception method | Contrast with this project |
|---|---|---|---|
| **Anduril Anvil / Lattice** | Kinetic interceptor drone | Autonomous ramming (optionally explosive 2nd gen), networked C2 (Lattice) | Closest concept match; commercial, closed, full-product with C2 network. This repo is the open, from-scratch guidance core for a comparable cheap interceptor |
| **Raytheon Coyote Block 2** | Jet-powered kinetic interceptor | Kinetic + warhead variants | Higher cost per engagement; proven but expensive against $1k-class drones |
| **Fortem DroneHunter F700** | Net-capture interceptor | Fires net, tows capture | Non-kinetic niche (forensics/crowds); different guidance problem (capture vs hit) |
| **MARSS Interceptor (MR/T)** | Kinetic interceptor group | Hard-kill + RF options | Similar concept; proprietary |
| **DroneShield / Dedrone / Elbit ReDrone** | Soft-kill C-UAS | RF jamming, takeover, spoofing | Complementary not competing; fails against autonomous/fiber-guided drones with no RF link — precisely the threat hard-kill interceptors address |
| **Gun/C-RAM layers (e.g., Stinger-class, gun systems)** | Missile/gun | Proximity-fuzed missiles | Cost asymmetry: multi-$100k shots vs $1k threats |
| **Mass FPV interceptors (Ukraine-style)** | Man-in-the-loop FPV ramming | Human-piloted collision | Proven at scale but non-autonomous; this project automates exactly the terminal-pilot role |
| **Gun+AI aiming systems (e.g., counter-FPV gunners)** | Directed fire | Predictive aiming | Short range; struggles against weaving targets beyond visual range |

**Positioning:** the project does not compete with full C-UAS products; it builds the **guidance software layer** that products like Anvil or Coyote spend the most engineering effort on, for a cost class (~3 kg airframe, commodity sensors) that the premium products do not serve. Against soft-kill vendors it is complementary — hard-kill is the fallback for RF-silent threats.

### 5.2 Comparable simulation/guidance frameworks

| Framework | What it offers | What this repo adds |
|---|---|---|
| **MATLAB/Simulink guidance toolboxes** | Missile/radar/EKF blocks, PN examples | Same math, but Python-open, deterministic-seeded, integration-tested, and closed-loop with a real flight stack |
| **Gazebo (+ ArduPilot/ROS 2)** | Full physics + sensors + real autopilot | Gazebo-class fidelity is *not* present; but this repo provides a fast deterministic fast-path for algorithm CI (1 s test runs) that Gazebo cannot |
| **AirSim / Colosseum, Flightmare, Isaac Sim** | Photorealistic vision sims | Those target perception training data; this repo's camera renderer is deliberately simple and the vision model itself is future work |
| **AFSIM / military engagement sims** | Campaign-level EW/radar realism | Out of scope here; single-radar idealization is a stated limitation |

**Honest differentiation:** the unique asset is not any single component — EKFs and PN are textbook — but the **end-to-end chain with statistical tracking validation, honest onboard sensor degradation, a real autopilot in the loop, Monte-Carlo reproducibility, and cross-implementation conformance testing**, all in a 13 kLOC open codebase two people can fully understand.

---

## 6. Technology Stack

| Layer | Choice | Where used |
|---|---|---|
| Language | Python 3.11–3.14, fully typed (`dataclasses`, `numpy.typing`) | entire repo |
| Math | NumPy (linear algebra, RNG), SciPy (solver support) | estimation, geometry, physics |
| State estimation | Hand-rolled 6-state CV EKF + Converted-Measurement KF, Joseph-form updates, NEES validation | both stacks |
| Coordinate frames | Hand-verified ENU↔NED and quaternion module (scalar-first quats, SLERP, exponential-map integration) | `frames.py`, `scenario_io.py` |
| Vision | OpenCV (`opencv-python`) — synthetic IR renderer, HUD compositing, template detector, CV pixel tracker | `camera_renderer.py`, `vision/` |
| Flight stack | **ArduPilot** — ArduCopter rate/thrust emulation + real ArduPlane SITL (QuadPlane tailsitter, `Q_TAILSIT_ENABLE=2`), MAVLink via `pymavlink` | `onboard/mavlink_bridge.py`, `sim/*_json_*` |
| Containerization | Docker (Ubuntu 24.04 base, official ArduPilot firmware binary, parameter files per airframe) | `docker/` |
| Scenario/config | YAML (`pyyaml`) with a frame-annotated canonical schema | both stacks |
| Visualization | Matplotlib (3D scenes, telemetry, Monte-Carlo overlays), OpenCV HUD + H.264 video generation (`ffmpeg`) | `visualization/`, `eval/generate_showcase_videos.py` |
| Testing | pytest (186 tests: unit + E2E intercept + Monte-Carlo-ish + cross-stack conformance at 1e-9 tolerance) | all |
| Packaging/CI | `pyproject.toml`/`requirements.txt` per package; pytest rootdir per package + repo-root conformance layer; deterministic seeds everywhere | repo |
| Target hardware (modeled) | 3 kg quadplane tailsitter (P1-SUN/Eolka class), InfiRay 640×512 uncooled thermal 9.1 mm lens, Raspberry-Pi-5-class onboard compute (stress-modeled: 50 ms latency, 10 % dropout), Hailo-class accelerator (plugin path) | configs, docs |

Deliberate absence of heavyweight dependencies (no ROS, no Gazebo, no deep-learning runtime *yet*) keeps the whole stack runnable on a laptop in seconds — an asset for algorithm iteration speed during a hackathon and for CI.

---

## 7. Why Our Team Is Well-Positioned to Solve This Problem

*(Evidence from the repository and its history, not claims.)*

1. **Full-stack ownership of the hard math.** The estimation stack is not a library call: hand-derived spherical measurement Jacobians verified by finite differences, Joseph-form covariance updates, NEES statistical consistency testing, and azimuth-wrap handling — the details that break real trackers. Guidance is likewise first-principles: true 3D PN with documented derivations (`docs/pursuit_trajectories.md`), PIP solving, bank-to-turn conversion, FOV management.
2. **Sim-to-real discipline from day one.** Instead of stopping at a perfect-controller sim, the team closed the loop with the actual ArduPilot flight stack inside Docker and reported *honest* results (3/10 hits on real-SITL Monte Carlo vs 16/20 in the tuned fast sim) — the correct engineering posture for guidance software destined for real hardware.
3. **Engineering rigor unusual for a hackathon timeline.** Deterministic seeds everywhere, typed code, 186 tests including a mathematical conformance layer that pins duplicated implementations together — which demonstrably caught a cross-stack divergence (PR #3's tracker-initiation change) the same day it was introduced, and was repaired within hours (PR #4).
4. **Velocity and focus.** Two people produced ~13.4 kLOC across a two-stage guidance architecture, two simulators, three Monte-Carlo harnesses, and a multi-target tracker in two working days, with merged-PR history showing incremental, reviewable units rather than one monolith.
5. **Cost-conscious design instincts.** Every sensor and compute choice in the stack maps to procurable commodity hardware (2 Hz radar, uncooled thermal camera, RPi5), and the stress scenarios model onboard-compute degradation explicitly — the mindset needed for a deployable cheap interceptor rather than a demo.
6. **Communication artifacts.** Two written math walkthroughs, per-package READMEs with verified-results tables, and demo-video generation built into the codebase — the project explains itself.

---

## 8. Presentation Mapping (suggested slide flow)

| Slide | Content source | Evaluation criterion served |
|---|---|---|
| 1. Use case | §1 (kill-chain concept, cost asymmetry) | Problem Understanding |
| 2. Problem | §2 (sub-problem table; the 35 m measurement as the hook) | Problem Understanding |
| 3. Solution architecture | §3.1 diagram + §3.2 components | Solution Relevance |
| 4. Live demo / results | §4.2 numbers, cockpit video, Monte-Carlo table | Solution Relevance |
| 5. Competitive landscape | §5.1 table (hard-kill vs soft-kill vs FPV) + §5.2 (vs Gazebo/Simulink) | Competitive Analysis |
| 6. Tech stack | §6 table + "no heavyweight deps" slide | Vibe Stack |
| 7. Team | §7 evidence bullets + development timeline graphic (2 days, 4 PRs, 186 tests) | Vibe Stack |

---

## Appendix A — Repository map (post-merge `main`)

```
ideas-shield-hackaton/
├── conftest.py + tests/                 # cross-stack conformance suite (26 tests)
├── drone_simulation/                    # ENU tactical tracking simulator (batch/scientific)
│   ├── config.py                        #   all parameters as documented dataclasses
│   ├── scenario_io.py + scenarios/      #   canonical frame-annotated scenarios (shared)
│   ├── geometry/                        #   ENU↔spherical, radial velocity, Jacobians, ellipses
│   ├── models/                          #   state, radar measurement dataclasses
│   ├── simulation/                      #   target motion (CV/turns/schedules), radar, PN interceptor, salvo
│   ├── estimation/                      #   KalmanFilter/RadarTracker, GNN multi-tracker, evaluation (RMSE/NEES)
│   ├── visualization/                   #   3D scene, metrics plots, pursuit sweeps, salvo plots
│   ├── docs/                            #   pursuit-trajectory math, non-linear-target walkthrough
│   └── tests/                           #   136 tests
└── terminal_guidance/                   # NED onboard guidance stack (real-time)
    ├── configs/                         #   camera intrinsics, airframe params, scenarios
    ├── onboard/                         #   radar_ekf bridge, mission FSM, PIP solver
    │   ├── guidance/                    #   true-3D-PN, tailsitter controller, LOS estimator
    │   └── vision/                      #   detector/tracker base classes + implementations
    ├── sim/                             #   6-DoF physics, autopilot emulators, JSON SITL physics, camera renderer
    ├── eval/                            #   scenario runner, live viewer, 3 Monte-Carlo harnesses, showcase videos, ArduPlane runner
    ├── docker/                          #   ArduPilot SITL images + airframe parameter files
    └── tests/                           #   24 tests
```

## Appendix B — Known gaps and risks (audit findings)

1. **Vision is the weakest link**: hand-crafted contrast detector + CV tracker; no trained thermal small-target model; Hailo plugin path is a stub. This is the most impactful next work item.
2. **`terminal_guidance` radar association uses ground-truth target IDs** (no measurement-level track initiation/association in the NED stack); the GNN multi-tracker exists only in `drone_simulation`. Porting it is a defined next step.
3. **Real-SITL path is wall-clock nondeterministic** (UDP physics, dropped frames skip simulation time) — exact CPAs are not reproducible; a fixed-timestep catch-up buffer would fix it.
4. **Docker build instructions have a known `COPY params/` path bug** (build fails as documented; results referenced in README predate it).
5. **Simplified aero** (cruciform normal-force model, no wing-lift distribution, no stall/gusts); constant wind only.
6. **Single radar site; no clutter, false alarms, multi-radar fusion, or EW effects.**
7. **FSM `ABORT`/`IMPACT` states are defined but never entered** (hit detection is external); no formal safety-case for the armed MAVLink bridge (`arm(force=True)`, SITL sockets bound to all interfaces).
8. **No HIL/flight-test data yet** — sim-to-real credibility currently rests on the ArduPilot SITL loop only.

---

*Report prepared 2026-12-07 from a read-only audit of `proc1v/ideas-shield-hackaton` (`main` @ `6e0fafd`, PRs #1–#4 reviewed; ~13.4 kLOC, 186 tests). No repository content was modified.*
