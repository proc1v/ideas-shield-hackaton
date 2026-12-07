"""Generate 5 HD (1280x720, 60 FPS, H.264) tactical cockpit showcase videos."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import cv2
import numpy as np

from eval.run_arduplane_sitl import run_arduplane_sitl_mission
from sim.world import SimulationResult, load_yaml, run_simulation


ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs" / "showcase_videos"
FFMPEG_BIN = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def _phase_color_bgr(raw_phase: str) -> tuple[int, int, int]:
    if "TERMINAL_OPTICAL_PN" in raw_phase:
        return (80, 235, 90)      # bright green: optical lock
    if "OPTICAL_HANDOVER" in raw_phase:
        return (0, 225, 255)      # yellow-cyan: optical detection <= 1 km
    if "TRANSITION_MIDCOURSE" in raw_phase:
        return (255, 175, 50)     # sky blue: radar echelon climb
    if "VERTICAL_LAUNCH" in raw_phase:
        return (60, 150, 255)     # orange: vertical boost
    return (160, 170, 180)        # gray: standby


def _draw_dashed_circle(
    img: np.ndarray,
    center: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    thickness: int = 1,
    n_segments: int = 36,
) -> None:
    if radius <= 2:
        return
    for i in range(0, n_segments, 2):
        a0 = 360.0 * i / n_segments
        a1 = 360.0 * (i + 1) / n_segments
        cv2.ellipse(
            img,
            center,
            (radius, radius),
            0.0,
            a0,
            a1,
            color,
            thickness,
            cv2.LINE_AA,
        )


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_px: int = 8,
) -> None:
    p1 = np.array(pt1, dtype=np.float64)
    p2 = np.array(pt2, dtype=np.float64)
    dist = float(np.linalg.norm(p2 - p1))
    if dist < 1.0:
        return
    n = max(1, int(dist / dash_px))
    for i in range(0, n, 2):
        a = p1 + (p2 - p1) * (i / n)
        b = p1 + (p2 - p1) * (min(n, i + 1) / n)
        cv2.line(
            img,
            (int(round(a[0])), int(round(a[1]))),
            (int(round(b[0])), int(round(b[1]))),
            color,
            thickness,
            cv2.LINE_AA,
        )


class ShowcaseVideoRecorder:
    """Composes 1280x720 cockpit showcase frames and encodes H.264 MP4 via ffmpeg."""

    WIDTH = 1280
    HEIGHT = 720
    FPS = 60.0

    def __init__(
        self,
        idx: int,
        title: str,
        subtitle: str,
        output_path: Path,
        handover_range_m: float = 1000.0,
    ) -> None:
        self.idx = idx
        self.title = title
        self.subtitle = subtitle
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp_path = self.output_path.with_name(f".{self.output_path.stem}_raw.mp4")
        self.handover_range_m = float(handover_range_m)

        self._writer = cv2.VideoWriter(
            str(self.tmp_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.FPS,
            (self.WIDTH, self.HEIGHT),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for {self.tmp_path}")

        self.interceptor_pts: list[tuple[np.ndarray, tuple[int, int, int]]] = []
        self.alt_pts: list[tuple[float, float, tuple[int, int, int]]] = []
        self.target_trails: dict[int, list[np.ndarray]] = {}
        self.handover_t_alt: tuple[float, float] | None = None
        self.handover_range_observed: float | None = None
        self.map_bounds: list[float] | None = None  # [e_min, e_max, n_min, n_max]
        self.last_frame: np.ndarray | None = None
        self.frame_count = 0

    def _update_map_bounds(self, points_ne: list[tuple[float, float]]) -> tuple[float, float, float, float]:
        xs = [p[1] for p in points_ne]  # East
        ys = [p[0] for p in points_ne]  # North
        pad = 280.0
        if self.map_bounds is None:
            e_min, e_max = min(xs) - pad, max(xs) + pad
            n_min, n_max = min(ys) - pad, max(ys) + pad
            span = max(e_max - e_min, n_max - n_min, 1400.0)
            ce = 0.5 * (e_min + e_max)
            cn = 0.5 * (n_min + n_max)
            self.map_bounds = [ce - 0.5 * span, ce + 0.5 * span, cn - 0.5 * span, cn + 0.5 * span]
        else:
            e_min, e_max, n_min, n_max = self.map_bounds
            margin = 80.0
            e_min = min(e_min, min(xs) - margin)
            e_max = max(e_max, max(xs) + margin)
            n_min = min(n_min, min(ys) - margin)
            n_max = max(n_max, max(ys) + margin)
            # Keep equal aspect ratio
            ew = e_max - e_min
            nh = n_max - n_min
            # Panel aspect ~464 / 260 = 1.78
            aspect = 440.0 / 248.0
            if ew / max(nh, 1.0) > aspect:
                need_h = ew / aspect
                cn = 0.5 * (n_min + n_max)
                n_min, n_max = cn - 0.5 * need_h, cn + 0.5 * need_h
            else:
                need_w = nh * aspect
                ce = 0.5 * (e_min + e_max)
                e_min, e_max = ce - 0.5 * need_w, ce + 0.5 * need_w
            self.map_bounds = [e_min, e_max, n_min, n_max]
        return tuple(self.map_bounds)  # type: ignore[return-value]

    def _draw_zoom_pip(self, canvas: np.ndarray, raw_bgr: np.ndarray, hud: dict) -> None:
        rng = float(hud.get("range_m", 1e9))
        if rng > self.handover_range_m + 50.0:
            return
        uv = hud.get("track_uv") or hud.get("cue_uv")
        if uv is None:
            return
        u_f, v_f = float(uv[0]), float(uv[1])
        h_raw, w_raw = raw_bgr.shape[:2]
        if not (0.0 <= u_f < w_raw and 0.0 <= v_f < h_raw):
            return

        half = 22  # 44x44 patch -> 154x154 = 3.5x zoom
        u_i, v_i = int(round(u_f)), int(round(v_f))
        padded = cv2.copyMakeBorder(
            raw_bgr, half, half, half, half, borderType=cv2.BORDER_REPLICATE
        )
        patch = padded[v_i : v_i + 2 * half, u_i : u_i + 2 * half]
        pip_size = 154
        zoomed = cv2.resize(patch, (pip_size, pip_size), interpolation=cv2.INTER_NEAREST)

        locked = bool(hud.get("optical_locked", False))
        border_col = (80, 235, 90) if locked else (0, 225, 255)
        px, py = 16 + 768 - 12 - pip_size, 64 + 614 - 30 - pip_size
        canvas[py : py + pip_size, px : px + pip_size] = zoomed
        cx, cy = px + pip_size // 2, py + pip_size // 2
        cv2.line(canvas, (cx - 10, cy), (cx - 3, cy), border_col, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx + 3, cy), (cx + 10, cy), border_col, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy - 10), (cx, cy - 3), border_col, 1, cv2.LINE_AA)
        cv2.line(canvas, (cx, cy + 3), (cx, cy + 10), border_col, 1, cv2.LINE_AA)
        cv2.rectangle(canvas, (px, py), (px + pip_size, py + pip_size), border_col, 2)
        cv2.rectangle(canvas, (px, py - 18), (px + pip_size, py), (18, 22, 28), -1)
        cv2.putText(
            canvas,
            f"ZOOM 3.5x ({'LOCKED' if locked else 'DET'})",
            (px + 6, py - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            border_col,
            1,
            cv2.LINE_AA,
        )

    def _draw_tactical_map(self, canvas: np.ndarray, hud: dict) -> None:
        x0, y0, pw, ph = 800, 64, 464, 296
        panel = canvas[y0 : y0 + ph, x0 : x0 + pw]
        panel[:] = (22, 27, 34)
        cv2.putText(
            panel,
            "TACTICAL MAP (TOP-DOWN E / N)",
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (215, 228, 240),
            1,
            cv2.LINE_AA,
        )

        pos_ned = hud.get("pos_ned")
        tgt_ned = hud.get("target_pos_ned")
        all_tgts = hud.get("all_targets_ned") or []
        if pos_ned is None or tgt_ned is None:
            cv2.rectangle(panel, (0, 0), (pw - 1, ph - 1), (55, 68, 86), 1)
            return

        points_ne = [(0.0, 0.0), (float(pos_ned[0]), float(pos_ned[1])), (float(tgt_ned[0]), float(tgt_ned[1]))]
        for _, tp in all_tgts:
            points_ne.append((float(tp[0]), float(tp[1])))
        e_min, e_max, n_min, n_max = self._update_map_bounds(points_ne)

        plot_x0, plot_y0 = 12, 34
        plot_w, plot_h = pw - 24, ph - 52

        def to_px(ned: np.ndarray | tuple[float, float]) -> tuple[int, int]:
            n_val, e_val = float(ned[0]), float(ned[1])
            u = plot_x0 + (e_val - e_min) / max(e_max - e_min, 1e-6) * plot_w
            v = plot_y0 + (n_max - n_val) / max(n_max - n_min, 1e-6) * plot_h
            return (
                int(np.clip(round(u), plot_x0 + 2, plot_x0 + plot_w - 2)),
                int(np.clip(round(v), plot_y0 + 2, plot_y0 + plot_h - 2)),
            )

        # Grid every 500 m
        step_m = 500.0
        e_g = np.ceil(e_min / step_m) * step_m
        while e_g < e_max:
            gx, _ = to_px((0.0, e_g))
            cv2.line(panel, (gx, plot_y0), (gx, plot_y0 + plot_h), (34, 41, 51), 1)
            e_g += step_m
        n_g = np.ceil(n_min / step_m) * step_m
        while n_g < n_max:
            _, gy = to_px((n_g, 0.0))
            cv2.line(panel, (plot_x0, gy), (plot_x0 + plot_w, gy), (34, 41, 51), 1)
            n_g += step_m

        # 1.0 km handover circle centered on assigned target (clipped cleanly inside panel)
        tgt_px = to_px(tgt_ned)
        rad_px = int(round(self.handover_range_m / max(e_max - e_min, 1e-6) * plot_w))
        _draw_dashed_circle(panel, tgt_px, rad_px, (0, 175, 220), 1, n_segments=32)

        # Target trails
        for tid, trail in self.target_trails.items():
            pts = [to_px(p) for p in trail[::2]] + [to_px(trail[-1])]
            for k in range(1, len(pts)):
                cv2.line(panel, pts[k - 1], pts[k], (70, 95, 240), 2, cv2.LINE_AA)
            cv2.circle(panel, pts[-1], 4, (65, 90, 255), -1, cv2.LINE_AA)
            cv2.putText(
                panel,
                f"T{tid}",
                (pts[-1][0] + 6, pts[-1][1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (120, 150, 255),
                1,
                cv2.LINE_AA,
            )

        # Interceptor trail colored by phase
        if len(self.interceptor_pts) >= 2:
            stride = 2 if len(self.interceptor_pts) > 120 else 1
            sampled = self.interceptor_pts[::stride]
            if sampled[-1] is not self.interceptor_pts[-1]:
                sampled.append(self.interceptor_pts[-1])
            for k in range(1, len(sampled)):
                p_prev = to_px(sampled[k - 1][0])
                p_cur = to_px(sampled[k][0])
                cv2.line(panel, p_prev, p_cur, sampled[k][1], 2, cv2.LINE_AA)

        # Launch origin & range line
        l_px = to_px((0.0, 0.0))
        cv2.drawMarker(panel, l_px, (200, 210, 225), cv2.MARKER_TRIANGLE_UP, 9, 1)
        int_px = to_px(pos_ned)
        _draw_dashed_line(panel, int_px, tgt_px, (150, 165, 185), 1, dash_px=6)
        cv2.circle(panel, int_px, 4, (80, 245, 130), -1, cv2.LINE_AA)

        cv2.rectangle(panel, (0, ph - 22), (pw, ph), (22, 27, 34), -1)
        cv2.putText(
            panel,
            f"Grid: 500m  |  Dashed ring: {self.handover_range_m/1000.0:.1f}km handover",
            (12, ph - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (150, 165, 180),
            1,
            cv2.LINE_AA,
        )
        cv2.rectangle(panel, (0, 0), (pw - 1, ph - 1), (55, 68, 86), 1)

    def _draw_altitude_profile(self, canvas: np.ndarray, hud: dict) -> None:
        x0, y0, pw, ph = 800, 372, 464, 196
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (22, 27, 34), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (55, 68, 86), 1)
        cv2.putText(
            canvas,
            "ECHELON ALTITUDE PROFILE (m)",
            (x0 + 12, y0 + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (215, 228, 240),
            1,
            cv2.LINE_AA,
        )
        if not self.alt_pts:
            return

        tgt_ned = hud.get("target_pos_ned")
        tgt_alt = -float(tgt_ned[2]) if tgt_ned is not None else 700.0
        t_max = max(18.0, self.alt_pts[-1][0] + 1.5)
        alt_peak = max([a for _, a, _ in self.alt_pts] + [tgt_alt, 200.0])
        y_max = float(np.ceil(alt_peak / 150.0) * 150.0 + 100.0)

        gx0, gy0 = x0 + 42, y0 + 34
        gw, gh = pw - 56, ph - 58

        def alt_px(t_s: float, a_m: float) -> tuple[int, int]:
            u = gx0 + (t_s / t_max) * gw
            v = gy0 + gh - (np.clip(a_m, 0.0, y_max) / y_max) * gh
            return int(round(u)), int(round(v))

        # Horizontal gridlines
        for frac in (0.0, 0.33, 0.66, 1.0):
            a_val = y_max * frac
            _, yy = alt_px(0.0, a_val)
            cv2.line(canvas, (gx0, yy), (gx0 + gw, yy), (34, 41, 51), 1)
            cv2.putText(
                canvas,
                f"{int(round(a_val))}",
                (x0 + 8, yy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (145, 158, 175),
                1,
                cv2.LINE_AA,
            )

        # Target altitude dashed line
        _, tgt_y = alt_px(0.0, tgt_alt)
        _draw_dashed_line(canvas, (gx0, tgt_y), (gx0 + gw, tgt_y), (70, 95, 240), 1, dash_px=6)
        cv2.putText(
            canvas,
            f"TGT {tgt_alt:.0f}m",
            (gx0 + gw - 70, max(gy0 + 12, tgt_y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.37,
            (110, 145, 255),
            1,
            cv2.LINE_AA,
        )

        # Altitude curve
        stride = 2 if len(self.alt_pts) > 160 else 1
        pts = self.alt_pts[::stride]
        if pts[-1] is not self.alt_pts[-1]:
            pts.append(self.alt_pts[-1])
        for k in range(1, len(pts)):
            p0 = alt_px(pts[k - 1][0], pts[k - 1][1])
            p1 = alt_px(pts[k][0], pts[k][1])
            cv2.line(canvas, p0, p1, pts[k][2], 2, cv2.LINE_AA)

        if self.handover_t_alt is not None:
            hx, hy = alt_px(self.handover_t_alt[0], self.handover_t_alt[1])
            cv2.drawMarker(canvas, (hx, hy), (0, 225, 255), cv2.MARKER_DIAMOND, 9, 2)
            cv2.putText(
                canvas,
                "1km HO",
                (min(gx0 + gw - 46, hx + 6), max(gy0 + 12, hy - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                (0, 225, 255),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            canvas,
            f"0s{' ' * 36}T+{self.alt_pts[-1][0]:.1f}s",
            (gx0, y0 + ph - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (145, 158, 175),
            1,
            cv2.LINE_AA,
        )

    def _draw_telemetry_card(self, canvas: np.ndarray, hud: dict) -> None:
        x0, y0, pw, ph = 800, 580, 464, 98
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (22, 27, 34), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + ph), (55, 68, 86), 1)

        spd = float(hud.get("speed_kmh", 0.0))
        vc = float(hud.get("vc_m_s", 0.0))
        rng = float(hud.get("range_m", 0.0))
        g_load = float(hud.get("g_load", 1.0))
        alt_m = float(hud.get("alt_m", 0.0))
        rmode = str(hud.get("radar_mode", "cartesian")).upper()
        raw_phase = str(hud.get("raw_phase", ""))
        col = _phase_color_bgr(raw_phase)

        cv2.putText(
            canvas,
            f"SPD {spd:5.1f} km/h   |   Vc {vc:5.1f} m/s   |   ALT {alt_m:5.1f} m",
            (x0 + 14, y0 + 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (235, 245, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"RNG {rng:7.1f} m    |   RADAR: {rmode}",
            (x0 + 14, y0 + 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (165, 225, 250),
            1,
            cv2.LINE_AA,
        )

        # G-load bar
        bar_x, bar_y, bar_w, bar_h = x0 + 14, y0 + 68, 230, 14
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (38, 45, 56), -1)
        fill_w = int(np.clip(g_load / 10.0, 0.0, 1.0) * bar_w)
        g_col = (80, 235, 90) if g_load < 6.0 else ((0, 200, 255) if g_load < 8.5 else (60, 90, 255))
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), g_col, -1)
        cv2.putText(
            canvas,
            f"{g_load:4.1f} g",
            (bar_x + bar_w + 10, bar_y + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            g_col,
            1,
            cv2.LINE_AA,
        )

        lock_txt = (
            "OPTICAL LOCKED"
            if "TERMINAL_OPTICAL_PN" in raw_phase
            else ("DETECTION <=1km" if "OPTICAL_HANDOVER" in raw_phase else "RADAR / ECHELON")
        )
        cv2.putText(
            canvas,
            lock_txt,
            (x0 + pw - 140, y0 + 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            col,
            1,
            cv2.LINE_AA,
        )

    def on_frame(self, raw_bgr: np.ndarray, hud_bgr: np.ndarray, hud_dict: dict) -> bool:
        raw_phase = str(hud_dict.get("raw_phase", hud_dict.get("phase", "")))
        col = _phase_color_bgr(raw_phase)
        t_s = float(hud_dict.get("time_s", 0.0))
        alt_m = float(hud_dict.get("alt_m", 0.0))
        rng = float(hud_dict.get("range_m", 0.0))

        pos_ned = hud_dict.get("pos_ned")
        if pos_ned is not None:
            self.interceptor_pts.append((np.asarray(pos_ned, dtype=np.float64), col))
        self.alt_pts.append((t_s, alt_m, col))
        for tid, tp in hud_dict.get("all_targets_ned") or []:
            self.target_trails.setdefault(int(tid), []).append(np.asarray(tp, dtype=np.float64))

        if self.handover_t_alt is None and raw_phase in ("OPTICAL_HANDOVER", "TERMINAL_OPTICAL_PN"):
            self.handover_t_alt = (t_s, alt_m)
            self.handover_range_observed = rng

        canvas = np.full((self.HEIGHT, self.WIDTH, 3), (18, 22, 28), dtype=np.uint8)

        # Header
        cv2.rectangle(canvas, (0, 0), (self.WIDTH, 48), (26, 32, 42), -1)
        cv2.line(canvas, (0, 48), (self.WIDTH, 48), (55, 68, 86), 1)
        cv2.putText(
            canvas,
            f"#{self.idx:02d}  {self.title}",
            (18, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (240, 246, 252),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            self.subtitle,
            (18, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (165, 182, 200),
            1,
            cv2.LINE_AA,
        )
        phase_disp = str(hud_dict.get("phase", raw_phase))
        cv2.putText(
            canvas,
            phase_disp,
            (self.WIDTH - 340, 31),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            col,
            1,
            cv2.LINE_AA,
        )

        # Left Panel: Camera HUD (640x512 -> 768x614) + Zoom PiP
        cam_scaled = cv2.resize(hud_bgr, (768, 614), interpolation=cv2.INTER_NEAREST)
        canvas[64 : 64 + 614, 16 : 16 + 768] = cam_scaled
        cv2.rectangle(canvas, (16, 64), (16 + 768, 64 + 614), (55, 68, 86), 1)
        self._draw_zoom_pip(canvas, raw_bgr, hud_dict)

        # Right column panels
        self._draw_tactical_map(canvas, hud_dict)
        self._draw_altitude_profile(canvas, hud_dict)
        self._draw_telemetry_card(canvas, hud_dict)

        self._writer.write(canvas)
        self.last_frame = canvas
        self.frame_count += 1
        return True

    def finalize(self, sr: SimulationResult, extra_note: str = "") -> Path:
        if self.last_frame is not None:
            end_frame = self.last_frame.copy()
            banner_col = (50, 195, 70) if sr.hit else (0, 165, 245)
            status_txt = "DIRECT HIT" if sr.hit else "CLOSEST APPROACH"
            note = f"  |  {extra_note}" if extra_note else ""
            txt = (
                f"{status_txt}  |  CPA {sr.cpa_m:.3f} m  |  LOCK {sr.optical_lock_pct_terminal:.1f}%  |  "
                f"MAX SPD {sr.max_speed_kmh:.1f} km/h{note}"
            )
            cv2.rectangle(end_frame, (16, 686), (self.WIDTH - 16, 714), (24, 30, 38), -1)
            cv2.rectangle(end_frame, (16, 686), (self.WIDTH - 16, 714), banner_col, 2)
            cv2.putText(
                end_frame,
                txt,
                (28, 705),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                banner_col,
                1,
                cv2.LINE_AA,
            )
            for _ in range(90):
                self._writer.write(end_frame)

        self._writer.release()

        subprocess.run(
            [
                FFMPEG_BIN,
                "-y",
                "-i",
                str(self.tmp_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(self.output_path),
            ],
            check=True,
            capture_output=True,
        )
        if self.tmp_path.exists():
            self.tmp_path.unlink()
        return self.output_path


@dataclass
class ShowcaseSummary:
    idx: int
    name: str
    path: Path
    hit: bool
    cpa_m: float
    handover_m: float
    lock_pct: float
    max_speed_kmh: float
    duration_s: float
    size_mb: float


def _video_1_ekf_maneuver() -> ShowcaseSummary:
    cfg = load_yaml(ROOT / "configs/scenarios/molniya_ekf_maneuver.yaml")
    out = OUT_DIR / "01_ekf_maneuver_intercept.mp4"
    rec = ShowcaseVideoRecorder(
        1,
        "Spherical EKF + S-Turn Maneuvering Molniya",
        "6-DoF | ENU Spherical EKF (2Hz, Pd=0.9) -> 1.0 km Optical Handover -> PN",
        out,
    )
    res = run_simulation(cfg, radar_mode="spherical_ekf", frame_callback=rec.on_frame)
    rec.finalize(res, extra_note="Spherical EKF + S-Turn")
    return ShowcaseSummary(
        1,
        "01 EKF + S-Turn Maneuver",
        out,
        res.hit,
        res.cpa_m,
        rec.handover_range_observed or float("nan"),
        res.optical_lock_pct_terminal,
        res.max_speed_kmh,
        (rec.frame_count + 90) / 60.0,
        out.stat().st_size / (1024 * 1024),
    )


def _video_2_highspeed_wind() -> ShowcaseSummary:
    cfg = load_yaml(ROOT / "configs/scenarios/molniya_fast_500.yaml")
    cfg["wind_ned"] = [6.0, -5.0, 0.0]
    out = OUT_DIR / "02_highspeed_500kmh_wind.mp4"
    rec = ShowcaseVideoRecorder(
        2,
        "High-Speed 475 km/h Dash vs 200 km/h Molniya + Crosswind",
        "6-DoF | Spherical EKF -> 850m Alt | Wind [6, -5, 0] m/s -> Optical PN",
        out,
    )
    res = run_simulation(cfg, radar_mode="spherical_ekf", frame_callback=rec.on_frame)
    rec.finalize(res, extra_note="Crosswind + 850m Echelon")
    return ShowcaseSummary(
        2,
        "02 High-Speed 475km/h + Wind",
        out,
        res.hit,
        res.cpa_m,
        rec.handover_range_observed or float("nan"),
        res.optical_lock_pct_terminal,
        res.max_speed_kmh,
        (rec.frame_count + 90) / 60.0,
        out.stat().st_size / (1024 * 1024),
    )


def _video_3_multi_target() -> ShowcaseSummary:
    cfg = load_yaml(ROOT / "configs/scenarios/molniya_multi_target.yaml")
    out = OUT_DIR / "03_multi_target_selection.mp4"
    rec = ShowcaseVideoRecorder(
        3,
        "Multi-Target Allocation (2 Simultaneous Molniya UAVs)",
        "6-DoF | Spherical EKF Multi-Track Scoring -> 1.0 km ROI Lock on Priority Target",
        out,
    )
    res = run_simulation(cfg, radar_mode="spherical_ekf", frame_callback=rec.on_frame)
    rec.finalize(res, extra_note=f"Target T{res.assigned_target_id} Locked")
    return ShowcaseSummary(
        3,
        "03 Multi-Target Selection",
        out,
        res.hit,
        res.cpa_m,
        rec.handover_range_observed or float("nan"),
        res.optical_lock_pct_terminal,
        res.max_speed_kmh,
        (rec.frame_count + 90) / 60.0,
        out.stat().st_size / (1024 * 1024),
    )


def _video_4_stress_weave() -> ShowcaseSummary:
    cfg = load_yaml(ROOT / "configs/scenarios/molniya_perp_350.yaml")
    cfg["hit_radius_m"] = 1.5
    cfg["camera_latency_s"] = 0.05
    cfg["drop_det_prob"] = 0.10
    cfg["targets"][0]["weave_amp_m_s"] = 3.5
    cfg["targets"][0]["weave_freq_hz"] = 0.20
    out = OUT_DIR / "04_stress_latency_dropout_weave.mp4"
    rec = ShowcaseVideoRecorder(
        4,
        "RPi5 Stress: 50ms Latency + 10% Frame Dropout + Weaving Target",
        "6-DoF | Spherical EKF -> 1.0 km Handover with Camera Lag & 3.5 m/s Target Weave",
        out,
    )
    res = run_simulation(cfg, radar_mode="spherical_ekf", frame_callback=rec.on_frame)
    rec.finalize(res, extra_note="50ms Lag + 10% Drop + Weave")
    return ShowcaseSummary(
        4,
        "04 Stress Latency/Drop/Weave",
        out,
        res.hit,
        res.cpa_m,
        rec.handover_range_observed or float("nan"),
        res.optical_lock_pct_terminal,
        res.max_speed_kmh,
        (rec.frame_count + 90) / 60.0,
        out.stat().st_size / (1024 * 1024),
    )


def _video_5_arduplane_sitl() -> ShowcaseSummary:
    out = OUT_DIR / "05_real_arduplane_sitl_ekf.mp4"
    rec = ShowcaseVideoRecorder(
        5,
        "Real ArduPlane QuadPlane Tailsitter SITL (QHOVER -> GUIDED -> QACRO)",
        "Real ArduPilot Binary (Docker 500Hz JSON) + Spherical EKF -> 1.0 km Optical PN",
        out,
    )
    ap_res = run_arduplane_sitl_mission(
        target_alt_m=646.4,
        target_speed_kmh=146.2,
        crossing_deg=86.1,
        speedup=2,
        radar_mode="spherical_ekf",
        handover_range_m=1000.0,
        name="showcase_arduplane_ekf",
        frame_callback=rec.on_frame,
    )
    sr = ap_res.sim_result
    rec.finalize(sr, extra_note="->".join(ap_res.modes_visited))
    return ShowcaseSummary(
        5,
        "05 Real ArduPlane SITL + EKF",
        out,
        sr.hit,
        sr.cpa_m,
        rec.handover_range_observed or float("nan"),
        sr.optical_lock_pct_terminal,
        sr.max_speed_kmh,
        (rec.frame_count + 90) / 60.0,
        out.stat().st_size / (1024 * 1024),
    )


RUNNERS = {
    1: _video_1_ekf_maneuver,
    2: _video_2_highspeed_wind,
    3: _video_3_multi_target,
    4: _video_4_stress_weave,
    5: _video_5_arduplane_sitl,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 5 HD tactical cockpit showcase videos")
    parser.add_argument(
        "--only",
        default="1,2,3,4,5",
        help="Comma-separated video indices to generate (default: 1,2,3,4,5)",
    )
    args = parser.parse_args()
    indices = [int(x.strip()) for x in args.only.split(",") if x.strip()]

    summaries: list[ShowcaseSummary] = []
    for idx in indices:
        if idx not in RUNNERS:
            raise ValueError(f"Unknown showcase video index: {idx}")
        print(f"Generating showcase video #{idx}...", flush=True)
        summaries.append(RUNNERS[idx]())

    print("\n" + "=" * 96)
    print(f"{'#':<3} {'Scenario':<30} {'Outcome':<8} {'CPA(m)':<8} {'HO(m)':<8} {'Lock%':<7} {'MaxSpd':<9} {'Dur(s)':<7} {'Size'}")
    print("-" * 96)
    for s in summaries:
        out_str = "HIT" if s.hit else "MISS"
        print(
            f"{s.idx:<3} {s.name:<30} {out_str:<8} {s.cpa_m:<8.3f} {s.handover_m:<8.1f} "
            f"{s.lock_pct:<7.1f} {s.max_speed_kmh:<9.1f} {s.duration_s:<7.1f} {s.size_mb:.2f} MB"
        )
    print("=" * 96)


if __name__ == "__main__":
    main()
