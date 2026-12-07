"""Central configuration for the drone trajectory / radar simulation.

Every tunable simulation parameter lives in this file. The mathematical
modules (``geometry``, ``simulation``, ``estimation``) never hard-code
scenario values; they receive them through the dataclasses defined here.

Conventions
-----------
* Frame: local ENU (East-North-Up), origin arbitrary but shared by all
  objects. X = East, Y = North, Z = Up.
* Units: SI everywhere (metres, seconds, m/s) except angles exposed to
  the user, which are in **degrees**.
* Azimuth: measured from North (+Y) clockwise towards East (+X),
  in [0, 360). A target due East has azimuth 90 deg.
* Elevation: angle above the local horizontal (XY) plane, in [-90, 90].
* Radial velocity: rate of change of range; positive = moving away
  from the radar (receding), negative = approaching.

To run a different scenario, either edit ``DEFAULT_CONFIG`` below or
build a new :class:`SimulationConfig` and pass it to ``main.run``.
Use :func:`dataclasses.replace` to override single fields.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

Vector3 = tuple[float, float, float]


@dataclass(frozen=True)
class TimeConfig:
    """Simulation clock.

    Attributes:
        duration_s: Total simulated time span [s].
        dt_s: Integration timestep of the ground-truth motion model [s].
            Must divide ``duration_s`` (to within floating tolerance).
    """

    duration_s: float = 120.0
    dt_s: float = 0.1


@dataclass(frozen=True)
class TargetConfig:
    """Ground-truth target (constant velocity or coordinated turn).

    Attributes:
        initial_position_m: Target position at t = 0, ENU [m].
        velocity_mps: Constant ENU velocity vector [m/s]; its magnitude is
            the flight speed, maintained by the turn model below.
        turn_rate_deg_s: Constant horizontal turn rate [deg/s]. ``0`` (the
            default) flies the exact straight line ``p0 + v t``. Non-zero
            values rotate the horizontal velocity by ``turn_rate * dt``
            every step (right-hand rule about the Up axis: positive =
            left turn as seen from above), producing a circular arc of
            radius ``speed / turn_rate`` at constant speed and altitude
            rate. This is the classic hard case for a constant-velocity
            tracking filter.
        turn_segments: Optional manoeuvre schedule overriding
            ``turn_rate_deg_s``: ``(duration_s, turn_rate_deg_s)`` pairs
            executed in order from t0; after the last segment the target
            flies straight for the rest of the simulated span. An empty
            tuple means "use ``turn_rate_deg_s``". Each segment preserves
            speed and vertical rate, so the path is a chain of straight
            stretches and circular arcs — an A-to-B transit with S-turns
            or dog-legs that makes forward progress and never closes a
            loop unless a schedule deliberately turns a full circle.
    """

    # |p0| ~= 4957 m from the radar at the origin.
    initial_position_m: Vector3 = (3000.0, 3900.0, 600.0)
    velocity_mps: Vector3 = (-25.0, -15.0, 1.5)
    turn_rate_deg_s: float = 0.0
    turn_segments: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class MeasurementErrorConfig:
    """Per-channel error magnitudes for a radar measurement.

    Used twice: as zero-mean noise standard deviations (precision) and as
    constant systematic biases (accuracy).

    Attributes:
        range_m: Range error [m].
        azimuth_deg: Azimuth error [deg].
        elevation_deg: Elevation error [deg].
        radial_velocity_mps: Radial-velocity error [m/s].
    """

    range_m: float = 0.0
    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0
    radial_velocity_mps: float = 0.0


@dataclass(frozen=True)
class RadarConfig:
    """Virtual radar sensor.

    Attributes:
        position_m: Fixed radar location, ENU [m].
        update_rate_hz: Measurement (scan) rate [Hz]. Scan instants are
            ``t0 + k / update_rate_hz``; they need not coincide with the
            truth timestep (truth is interpolated, exact for CV motion).
        max_range_m: Targets beyond this slant range are never detected [m].
        detection_probability: Probability (0..1] that an in-range target
            produces a detection on a given scan. Values < 1 simulate
            missed detections.
        noise: Standard deviation of zero-mean Gaussian noise per channel
            (measurement *precision*).
        bias: Constant systematic offset added to every measurement
            (measurement *accuracy*). Zero for an ideally calibrated radar.
    """

    position_m: Vector3 = (0.0, 0.0, 0.0)
    update_rate_hz: float = 2.0
    max_range_m: float = 10_000.0
    detection_probability: float = 0.9
    noise: MeasurementErrorConfig = field(
        default_factory=lambda: MeasurementErrorConfig(
            range_m=5.0,
            azimuth_deg=0.3,
            elevation_deg=0.3,
            radial_velocity_mps=0.5,
        )
    )
    bias: MeasurementErrorConfig = field(default_factory=MeasurementErrorConfig)


@dataclass(frozen=True)
class KalmanConfig:
    """Tracking filter.

    Attributes:
        mode: ``"converted"`` - linear KF on radar measurements converted
            to Cartesian position (radial velocity unused);
            ``"ekf"`` - extended KF directly on (range, az, el, radial
            velocity).
        process_noise_psd: Power spectral density q of the continuous
            white-noise acceleration model [m^2/s^3]. Larger values let the
            filter follow manoeuvres faster at the cost of more noise.
        initial_velocity_std_mps: 1-sigma uncertainty assigned to each
            velocity component at track initialisation [m/s].
        measurement_noise: Noise the filter *assumes* for the radar. ``None``
            means "use the radar's true noise" (matched filter).
    """

    mode: Literal["converted", "ekf"] = "ekf"
    process_noise_psd: float = 0.05
    initial_velocity_std_mps: float = 50.0
    measurement_noise: MeasurementErrorConfig | None = None


@dataclass(frozen=True)
class InterceptorConfig:
    """Proportional-navigation interceptor engaging the target.

    The interceptor is a constant-speed point mass: guidance commands
    only lateral acceleration (pure proportional navigation, PPN), so
    the flight is a smooth curve from launch to the intercept point.

    Attributes:
        enabled: Run the engagement as part of the pipeline.
        launch_position_m: Launch site, ENU [m].
        launch_delay_s: Time the interceptor waits at the launch site
            before departing [s] (>= 0). The target state at launch is
            evaluated at ``t0 + launch_delay_s``.
        speed_mps: Constant flight speed [m/s] (> 0). Must exceed the
            target speed for an intercept to be possible.
        initial_heading: Initial velocity direction: ``"lead"`` aims at
            the analytic lead (collision-course) intercept point of the
            constant-velocity target, ``"target"`` boresights the target
            at the moment of launch (PN then pulls the lead).
        nav_constant: PN navigation constant N (> 0). Typical 3-5;
            larger values lead harder and are more noise-sensitive.
        max_lateral_accel_mps2: Guidance command saturation [m/s^2]
            (> 0). 150 is about 15 g.
        guidance_dt_s: Guidance/integration timestep [s] (> 0). Smaller
            values resolve the endgame better.
        max_flight_time_s: Flight time after which the engagement is
            abandoned [s] (> 0).
        capture_radius_m: Closest approach within which the engagement
            counts as a hit (proximity fuze) [m] (>= 0).
        heading_offset_deg: Launch heading offset from the aim direction
            [deg]. 0 (default) flies straight at the aim point. Non-zero
            values rotate the initial heading within the plane chosen by
            ``heading_offset_axis``, so PN must bend the flight back onto
            the collision course - a parabola-like pursuit arc that keeps
            the target at varying aspect angles and leaves room for camera
            manoeuvres. Negative values curve to the opposite side.
        heading_offset_axis: Plane of the heading offset: ``"lateral"``
            (horizontal, perpendicular to the line of sight) or
            ``"vertical"`` (loft in the vertical plane containing the
            line of sight).
        guidance_source: What the guidance consumes each step: ``"truth"``
            (default) reads the exact ground-truth target state - best
            case, isolates the guidance law. ``"track"`` reads the radar +
            Kalman-filter track instead: causal scan-rate states predicted
            forward between updates, so real sensor noise and filter lag
            reach the miss distance. Only the pipeline (``main.run``)
            honours this; direct ``simulate_intercept`` calls choose via
            ``target_trajectory`` / ``target_track``.
    """

    enabled: bool = True
    launch_position_m: Vector3 = (0.0, 0.0, 0.0)
    launch_delay_s: float = 0.0
    speed_mps: float = 150.0
    initial_heading: Literal["lead", "target"] = "lead"
    nav_constant: float = 4.0
    max_lateral_accel_mps2: float = 150.0
    guidance_dt_s: float = 0.01
    max_flight_time_s: float = 120.0
    capture_radius_m: float = 25.0
    heading_offset_deg: float = 0.0
    heading_offset_axis: Literal["lateral", "vertical"] = "lateral"
    guidance_source: Literal["truth", "track"] = "truth"


@dataclass(frozen=True)
class VisualizationConfig:
    """Plot output.

    Attributes:
        output_dir: Directory for saved figures, relative to the
            ``drone_simulation/`` project folder (``--output-dir`` overrides).
        show: Open interactive matplotlib windows after saving.
        dpi: Resolution of saved PNGs.
        scale_bar_m: Length of the 3D distance scale bar [m]; ``None``
            picks a round number automatically.
    """

    output_dir: str = "output"
    show: bool = True
    dpi: int = 150
    scale_bar_m: float | None = None


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level configuration bundle.

    Attributes:
        seed: Seed for the random generator. Same seed -> identical run.
            ``None`` gives a non-deterministic run.
    """

    seed: int | None = 42
    time: TimeConfig = field(default_factory=TimeConfig)
    target: TargetConfig = field(default_factory=TargetConfig)
    radar: RadarConfig = field(default_factory=RadarConfig)
    kalman: KalmanConfig = field(default_factory=KalmanConfig)
    interceptor: InterceptorConfig = field(default_factory=InterceptorConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)


@dataclass(frozen=True)
class SalvoConfig:
    """Multi-target salvo scenario: targets paired with interceptors by index.

    Phase A of the multi-target roadmap: each target runs its own radar +
    Kalman chain (association by truth label — the Phase A simplification),
    and interceptor ``i`` is flown against target ``i``.

    Attributes:
        targets: Target configurations ``(N,)``.
        interceptors: Interceptor configurations ``(N,)``, paired by index
            with ``targets``.
    """

    targets: tuple[TargetConfig, ...]
    interceptors: tuple[InterceptorConfig, ...]

    def __post_init__(self) -> None:
        if len(self.targets) != len(self.interceptors):
            raise ValueError("targets and interceptors must be paired by index (same length)")
        if len(self.targets) == 0:
            raise ValueError("a salvo needs at least one target")


DEFAULT_CONFIG = SimulationConfig()

# Phase A multi-target salvo: two targets on parallel A-to-B transits
# (150 km/h, dog-legs), each engaged by its own interceptor from a ground
# site astern of its route, with staggered launch times. Targets are
# paired with interceptors by index; each target runs its own radar +
# Kalman chain (association by truth label - the Phase A simplification).
SALVO_CONFIG = SalvoConfig(
    targets=(
        TargetConfig(
            initial_position_m=(6000.0, 3000.0, 500.0),
            velocity_mps=(-36.0, -21.0, 1.2),
            turn_segments=((100.0, 0.0), (30.0, 2.0), (470.0, 0.0)),
        ),
        TargetConfig(
            initial_position_m=(2000.0, 5500.0, 600.0),
            velocity_mps=(-36.0, -21.0, 1.2),
            turn_segments=((40.0, 0.0), (20.0, 1.5), (540.0, 0.0)),
        ),
    ),
    interceptors=(
        InterceptorConfig(
            launch_position_m=(8158.0, 4258.0, 0.0),
            heading_offset_deg=25.0,
        ),
        InterceptorConfig(
            launch_position_m=(4295.0, 6754.0, 0.0),
            heading_offset_deg=25.0,
            launch_delay_s=40.0,
        ),
    ),
)

# Tail-chase scenario: the interceptor launches from a ground site astern
# of the target (behind it, along its own direction of travel) with a
# heading offset, so it overtakes the target from behind instead of meeting
# it head-on. Low closure rate (150 - 29 = 121 m/s along the track) keeps
# the target in view for a long, slow chase - more room for camera
# manoeuvres than the head-on meeting at the radar.
CHASE_CONFIG = SimulationConfig(
    interceptor=InterceptorConfig(
        launch_position_m=(5000.0, 5200.0, 0.0),
        heading_offset_deg=25.0,
    )
)

# Ground launch sites for the tail-chase start-location study (``--sites``).
# All astern of the target's initial position, at increasing distance and
# lateral offset - from a short easy chase to long and oblique quartering
# engagements.
CHASE_START_SITES: dict[str, Vector3] = {
    "stern_close": (4030.0, 4520.0, 0.0),     # 1.2 km astern, on the track
    "stern_far": (6010.0, 5710.0, 0.0),       # 3.5 km astern, on the track
    "rear_left": (3520.0, 5960.0, 0.0),       # 1.5 km astern + 1.5 km left of it
    "rear_right": (5750.0, 3210.0, 0.0),      # 2.0 km astern + 2.0 km right of it
    "rear_deep_left": (3860.0, 7340.0, 0.0),  # 2.5 km astern + 2.5 km left
}

# Turn rates for the target-trajectory example gallery (``--examples``):
# a straight line plus coordinated turns of increasing severity. The turn
# radius is speed / rate, so the arcs tighten from ~830 m (2 deg/s) to
# ~185 m (9 deg/s) for the default 29.2 m/s target.
TARGET_TURN_EXAMPLES: dict[str, float] = {
    "straight": 0.0,
    "turn_2": 2.0,
    "turn_4": 4.0,
    "turn_6": 6.0,
    "turn_9": 9.0,
}

# Phase B crossing-target scenario (--multi): two transits at constant
# altitude that pass through the same point at the same time (~t = 124 s)
# - the canonical track-swap stress test for the multi-tracker.
CROSSING_TRANSITS: tuple[TargetConfig, ...] = (
    TargetConfig(initial_position_m=(6000.0, 3000.0, 500.0), velocity_mps=(-36.0, -21.0, 0.0)),
    TargetConfig(initial_position_m=(-2191.0, 3492.0, 500.0), velocity_mps=(30.0, -25.0, 0.0)),
)
CROSSING_DURATION_S: float = 240.0


@dataclass(frozen=True)
class ClosedLoopSalvoConfig:
    """Phase C closed-loop salvo: assignment, track guidance, kills end tracks.

    Attributes:
        targets: Target configurations, paired by index with interceptors.
        interceptors: Interceptor configurations ``(N,)``.
        guidance_source: ``"track"`` (default) guides each interceptor with
            its target's radar + Kalman track; ``"truth"`` uses the exact
            ground truth. The engagement is always scored against truth.
        decision_time_s: Time at which the assignment is computed from the
            tracks (before any kill can occur).
        max_iterations: Cap on the kill-time fixed-point iterations.
    """

    targets: tuple[TargetConfig, ...]
    interceptors: tuple[InterceptorConfig, ...]
    guidance_source: Literal["truth", "track"] = "track"
    decision_time_s: float = 2.5
    max_iterations: int = 5

    def __post_init__(self) -> None:
        if len(self.targets) != len(self.interceptors):
            raise ValueError("targets and interceptors must be paired by index (same length)")
        if len(self.targets) == 0:
            raise ValueError("a salvo needs at least one target")
        if self.guidance_source not in ("truth", "track"):
            raise ValueError(f"unknown guidance_source {self.guidance_source!r}")


CLOSED_LOOP_SALVO_CONFIG = ClosedLoopSalvoConfig(
    targets=SALVO_CONFIG.targets,
    interceptors=tuple(
        replace(ic, guidance_source="track") for ic in SALVO_CONFIG.interceptors
    ),
)
