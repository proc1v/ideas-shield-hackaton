"""Molniya-class UAV target simulator (1..N simultaneous targets)."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


def _molniya_local_mesh() -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    """Return 3D wireframe/polygon parts for a Molniya-class UAV (2.2 m span x 1.5 m length).

    Local target body frame: +X forward, +Y right wing, +Z down.
    Returns list of (Nx3 vertices, BGR base color).
    """
    # Main high-aspect straight/slightly tapered wing: span 2.2 m (-1.1..+1.1), chord ~0.28 m
    wing = np.array(
        [
            [0.20, -1.10, -0.02],
            [0.25, 0.0, -0.02],
            [0.20, 1.10, -0.02],
            [-0.08, 1.10, -0.02],
            [-0.10, 0.0, -0.02],
            [-0.08, -1.10, -0.02],
        ],
        dtype=np.float64,
    )
    # Fuselage body: length 1.5 m (-0.85..+0.65)
    fuselage = np.array(
        [
            [0.65, 0.0, 0.0],
            [0.25, -0.10, 0.02],
            [-0.85, -0.05, 0.02],
            [-0.85, 0.05, 0.02],
            [0.25, 0.10, 0.02],
        ],
        dtype=np.float64,
    )
    # Horizontal tail / V-tail stabilizers
    tail = np.array(
        [
            [-0.65, -0.35, -0.08],
            [-0.62, 0.0, 0.0],
            [-0.65, 0.35, -0.08],
            [-0.85, 0.35, -0.08],
            [-0.85, -0.35, -0.08],
        ],
        dtype=np.float64,
    )
    return [
        (wing, (42, 46, 52)),
        (fuselage, (30, 34, 40)),
        (tail, (48, 52, 58)),
    ]


@dataclass
class TargetSpec:
    target_id: int
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    wingspan_m: float = 2.2
    length_m: float = 1.5
    weave_amp_m_s: float = 0.0
    weave_freq_hz: float = 0.0
    turn_rate_deg_s: float = 0.0
    turn_segments: tuple[tuple[float, float], ...] = ()


@dataclass
class TargetState:
    target_id: int
    pos_ned: np.ndarray
    vel_ned: np.ndarray
    wingspan_m: float = 2.2
    length_m: float = 1.5
    base_vel_ned: np.ndarray = field(default_factory=lambda: np.zeros(3))
    weave_amp_m_s: float = 0.0
    weave_freq_hz: float = 0.0
    turn_rate_deg_s: float = 0.0
    turn_segments: tuple[tuple[float, float], ...] = ()
    time_s: float = 0.0

    def body_to_ned_matrix(self) -> np.ndarray:
        """Rotation matrix mapping target local body (+X fwd, +Y right, +Z down) to NED."""
        v = self.vel_ned
        speed = float(np.linalg.norm(v))
        x_b = v / speed if speed > 1e-3 else np.array([1.0, 0.0, 0.0])
        up_ned = np.array([0.0, 0.0, -1.0])
        y_b = np.cross(x_b, up_ned)
        yn = float(np.linalg.norm(y_b))
        if yn < 1e-4:
            y_b = np.array([0.0, 1.0, 0.0])
        else:
            y_b /= yn
        z_b = np.cross(x_b, y_b)
        z_b /= np.linalg.norm(z_b)
        return np.column_stack([x_b, y_b, z_b])


class TargetSimulator:
    """Propagates 1..N Molniya-class UAV targets in NED."""

    def __init__(self, specs: list[TargetSpec]) -> None:
        self._initial_specs = specs
        self.mesh_parts = _molniya_local_mesh()
        self.targets: dict[int, TargetState] = {}
        self.reset()

    def reset(self) -> None:
        self.targets = {}
        for sp in self._initial_specs:
            v0 = np.asarray(sp.vel_ned, dtype=np.float64).copy()
            self.targets[sp.target_id] = TargetState(
                target_id=sp.target_id,
                pos_ned=np.asarray(sp.pos_ned, dtype=np.float64).copy(),
                vel_ned=v0.copy(),
                base_vel_ned=v0.copy(),
                wingspan_m=sp.wingspan_m,
                length_m=sp.length_m,
                weave_amp_m_s=sp.weave_amp_m_s,
                weave_freq_hz=sp.weave_freq_hz,
                turn_rate_deg_s=float(sp.turn_rate_deg_s),
                turn_segments=tuple((float(d), float(r)) for d, r in sp.turn_segments),
                time_s=0.0,
            )

    @staticmethod
    def _active_turn_rate_deg_s(t: TargetState, dt_s: float) -> float:
        """Rate for the step starting at ``t.time_s``.

        Segment boundaries are quantized to step indices exactly like
        ``drone_simulation.simulation.target_motion.simulate_turn_schedule``
        (``k0 = round(elapsed/dt)``), so both steppers agree even when
        segment durations are not integer multiples of the timestep.
        """
        if t.turn_segments:
            step_index = int(round(t.time_s / dt_s))
            elapsed = 0.0
            for dur_s, rate_deg_s in t.turn_segments:
                k0 = int(round(elapsed / dt_s))
                k1 = int(round((elapsed + float(dur_s)) / dt_s))
                if k0 <= step_index < k1:
                    return float(rate_deg_s)
                elapsed += float(dur_s)
            return 0.0
        return float(t.turn_rate_deg_s)

    @staticmethod
    def _weave_velocity(t: TargetState, time_s: float) -> np.ndarray:
        """Base velocity plus the sinusoidal weave (terminal_guidance extension)."""
        v_base = t.base_vel_ned
        horiz = np.array([-v_base[1], v_base[0], 0.0], dtype=np.float64)
        hn = float(np.linalg.norm(horiz))
        if hn > 1e-3:
            horiz /= hn
        return v_base + horiz * (
            t.weave_amp_m_s * np.sin(2.0 * np.pi * t.weave_freq_hz * time_s)
        )

    def step(self, dt: float) -> None:
        """Advance all targets by ``dt``.

        Matches ``drone_simulation.simulation.target_motion`` semantics:
        position advances with the *pre-turn* velocity, and the velocity
        rotation for the next step is applied afterwards (see
        ``simulate_coordinated_turn`` / ``simulate_turn_schedule``).
        The weave is a terminal_guidance-only extension evaluated on top
        of the turn schedule; it has no drone_simulation counterpart and
        is excluded from the cross-stack conformance tests.
        """
        if dt <= 0.0:
            return
        for t in self.targets.values():
            weave_on = t.weave_amp_m_s > 0.0 and t.weave_freq_hz > 0.0

            # 1. Advance position with the PRE-turn velocity (weave evaluated
            #    at the current time, before the clock advances).
            v_step = self._weave_velocity(t, t.time_s) if weave_on else t.base_vel_ned
            t.pos_ned = t.pos_ned + v_step * dt

            # 2. Rotate the base velocity about Down for the next step.
            omega_deg_s = self._active_turn_rate_deg_s(t, dt)
            if abs(omega_deg_s) > 1e-9:
                d = float(np.deg2rad(omega_deg_s) * dt)
                c, s = float(np.cos(d)), float(np.sin(d))
                vn, ve, vd = (
                    float(t.base_vel_ned[0]),
                    float(t.base_vel_ned[1]),
                    float(t.base_vel_ned[2]),
                )
                t.base_vel_ned = np.array(
                    [c * vn + s * ve, -s * vn + c * ve, vd],
                    dtype=np.float64,
                )

            # 3. Advance the clock and refresh the reported velocity.
            t.time_s += dt
            t.vel_ned = (
                self._weave_velocity(t, t.time_s) if weave_on else t.base_vel_ned.copy()
            )

    def get_target(self, target_id: int) -> TargetState:
        return self.targets[target_id]

    def all_targets(self) -> list[TargetState]:
        return list(self.targets.values())
