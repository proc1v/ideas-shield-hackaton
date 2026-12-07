"""Pluggable optical small-target detector for 640x512 nose camera."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    u: float
    v: float
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    area_px: float
    snr: float
    confidence: float


class BaseTargetDetector(ABC):
    """Interface for replaceable optical/IR target detectors (CPU or Hailo)."""

    @abstractmethod
    def detect(
        self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None
    ) -> list[Detection]:
        """Return detections sorted by descending confidence/SNR."""


class ContrastSmallTargetDetector(BaseTargetDetector):
    """Local background-residual detector tuned for 1.5-25 px UAVs in sky/clouds."""

    def __init__(
        self,
        bg_kernel_size: int = 31,
        snr_thresh: float = 4.5,
        min_contrast: float = 12.0,
        min_area_px: int = 1,
        max_area_px: int = 2500,
    ) -> None:
        self.bg_kernel_size = int(bg_kernel_size) | 1  # must be odd
        self.snr_thresh = float(snr_thresh)
        self.min_contrast = float(min_contrast)
        self.min_area_px = int(min_area_px)
        self.max_area_px = int(max_area_px)

    def detect(
        self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None
    ) -> list[Detection]:
        h, w = frame_bgr.shape[:2]
        if roi is not None:
            x0 = max(0, int(roi[0]))
            y0 = max(0, int(roi[1]))
            x1 = min(w, int(roi[2]))
            y1 = min(h, int(roi[3]))
            if x1 - x0 < 8 or y1 - y0 < 8:
                x0, y0, x1, y1 = 0, 0, w, h
        else:
            x0, y0, x1, y1 = 0, 0, w, h

        patch_bgr = frame_bgr[y0:y1, x0:x1]
        gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)

        # Fast 2x-downsampled median background: 4x faster and preserves large close-range targets
        gh, gw = gray.shape[:2]
        if gh >= 24 and gw >= 24:
            small = cv2.resize(gray, (gw // 2, gh // 2), interpolation=cv2.INTER_AREA)
            k_small = min(21, (min(small.shape[:2]) - 1) | 1)
            k_small = max(5, k_small)
            bg_small = cv2.medianBlur(small, k_small)
            bg = cv2.resize(bg_small, (gw, gh), interpolation=cv2.INTER_LINEAR)
        else:
            k = min(self.bg_kernel_size, (min(gh, gw) - 1) | 1)
            k = max(5, k)
            bg = cv2.medianBlur(gray, k)
        residual = cv2.absdiff(gray, bg).astype(np.float32)

        # Robust noise estimate using MAD (unaffected by bright/dark target outliers)
        med = float(np.median(residual))
        mad = float(np.median(np.abs(residual - med)))
        sigma = max(1.4826 * mad, 1.5)
        thresh = max(self.min_contrast, med + self.snr_thresh * sigma)

        mask_raw = (residual >= thresh).astype(np.uint8)
        # Light dilation bridges tiny gaps on thin wings without merging distant noise
        mask = cv2.dilate(mask_raw, np.ones((3, 3), dtype=np.uint8), iterations=1)

        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        detections: list[Detection] = []
        for idx in range(1, n_labels):
            bx, by, bw, bh, area = stats[idx]
            if area < self.min_area_px or area > self.max_area_px:
                continue
            if roi is None and (bw > 45 or bh > 45):
                continue

            sub_raw = mask_raw[by : by + bh, bx : bx + bw]
            sub_mask = labels[by : by + bh, bx : bx + bw] == idx
            raw_pixels = int(np.sum(sub_raw & sub_mask))
            if raw_pixels < (2 if roi is None else 1):
                continue

            sub_res = residual[by : by + bh, bx : bx + bw]
            weights = np.where(sub_mask, sub_res, 0.0)
            w_sum = float(np.sum(weights))
            if w_sum <= 1e-6:
                continue

            xs = np.arange(bx, bx + bw, dtype=np.float32)[None, :]
            ys = np.arange(by, by + bh, dtype=np.float32)[:, None]
            u_local = float(np.sum(weights * xs) / w_sum)
            v_local = float(np.sum(weights * ys) / w_sum)

            peak = float(np.max(weights))
            snr = peak / sigma
            conf = float(np.clip((snr - self.snr_thresh) / 10.0, 0.05, 1.0))

            detections.append(
                Detection(
                    u=x0 + u_local,
                    v=y0 + v_local,
                    bbox=(x0 + int(bx), y0 + int(by), x0 + int(bx + bw), y0 + int(by + bh)),
                    area_px=float(area),
                    snr=float(snr),
                    confidence=conf,
                )
            )

        detections.sort(key=lambda d: (d.snr, d.area_px), reverse=True)
        return detections
