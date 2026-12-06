"""Optional synthetic dataset exporter (YOLO labels + JSONL metadata) for IR/CV teammates."""

from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np

from sim.camera_renderer import TargetRenderTruth


class DatasetLogger:
    """Saves raw 640x512 frames, YOLO bbox labels, and physical metadata."""

    def __init__(self, out_dir: str | Path, img_w: int = 640, img_h: int = 512) -> None:
        self.out_dir = Path(out_dir)
        self.images_dir = self.out_dir / "images"
        self.labels_dir = self.out_dir / "labels"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.labels_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.out_dir / "metadata.jsonl"
        self._meta_fp = open(self.meta_path, "w", encoding="utf-8")
        self.img_w = img_w
        self.img_h = img_h
        self._idx = 0

    def log_frame(
        self,
        frame_bgr: np.ndarray,
        truths: list[TargetRenderTruth],
        time_s: float,
        q_ned_from_copter: np.ndarray,
        pos_ned: np.ndarray,
        vel_ned: np.ndarray,
    ) -> None:
        stem = f"frame_{self._idx:06d}"
        cv2.imwrite(str(self.images_dir / f"{stem}.png"), frame_bgr)

        label_lines: list[str] = []
        truth_records: list[dict] = []
        for tr in truths:
            if not tr.in_frame:
                continue
            bw = max(2.0, tr.w_px) / self.img_w
            bh = max(2.0, tr.h_px) / self.img_h
            cx = np.clip(tr.u / self.img_w, 0.0, 1.0)
            cy = np.clip(tr.v / self.img_h, 0.0, 1.0)
            label_lines.append(
                f"0 {cx:.6f} {cy:.6f} {min(1.0, bw):.6f} {min(1.0, bh):.6f}"
            )
            truth_records.append(
                {
                    "target_id": tr.target_id,
                    "range_m": round(tr.range_m, 3),
                    "u": round(tr.u, 3),
                    "v": round(tr.v, 3),
                    "w_px": round(tr.w_px, 3),
                    "h_px": round(tr.h_px, 3),
                }
            )

        (self.labels_dir / f"{stem}.txt").write_text(
            "\n".join(label_lines), encoding="utf-8"
        )
        record = {
            "frame": stem,
            "time_s": round(time_s, 4),
            "pos_ned": [round(float(x), 3) for x in pos_ned],
            "vel_ned": [round(float(x), 3) for x in vel_ned],
            "q_ned_from_copter": [round(float(x), 6) for x in q_ned_from_copter],
            "targets": truth_records,
        }
        self._meta_fp.write(json.dumps(record) + "\n")
        self._idx += 1

    def close(self) -> None:
        if not self._meta_fp.closed:
            self._meta_fp.close()
