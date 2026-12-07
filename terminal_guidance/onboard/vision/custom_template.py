"""Plugin loader & copy-paste templates for custom CV detectors and trackers."""

from __future__ import annotations

import importlib
import inspect
from typing import Any
import numpy as np

from onboard.frames import CameraIntrinsics, FirmwareMode
from onboard.vision.detector import BaseTargetDetector, ContrastSmallTargetDetector, Detection
from onboard.vision.tracker import (
    BaseTargetTracker,
    OpticalTracker,
    TrackerOutput,
)


def load_plugin(spec: str, **context_kwargs: Any) -> Any:
    """Instantiate a detector/tracker class from a 'package.module:ClassName' spec."""
    if ":" not in spec:
        raise ValueError(
            f"Plugin spec must be in 'package.module:ClassName' format, got {spec!r}"
        )
    mod_name, cls_name = spec.split(":", 1)
    module = importlib.import_module(mod_name.strip())
    cls = getattr(module, cls_name.strip())

    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    accepts_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_varkw:
        return cls(**context_kwargs)
    filtered = {k: v for k, v in context_kwargs.items() if k in params}
    return cls(**filtered)


class ExampleCustomDetector(BaseTargetDetector):
    """Template detector: replace `detect()` with YOLO / Hailo / custom IR inference."""

    def __init__(self, intrinsics: CameraIntrinsics | None = None) -> None:
        self.intrinsics = intrinsics
        self._inner = ContrastSmallTargetDetector()

    def detect(
        self, frame_bgr: np.ndarray, roi: tuple[int, int, int, int] | None = None
    ) -> list[Detection]:
        return self._inner.detect(frame_bgr, roi=roi)


class ExampleCustomTracker(BaseTargetTracker):
    """Template tracker: replace `update()` with DeepSORT / CSRT / KCF / ByteTrack."""

    def __init__(
        self,
        intrinsics: CameraIntrinsics | None = None,
        firmware_mode: FirmwareMode = "arducopter_90deg",
    ) -> None:
        intr = intrinsics or CameraIntrinsics(
            width=640, height=512, fx=758.333333, fy=758.333333, cx=320.0, cy=256.0
        )
        self._inner = OpticalTracker(intrinsics=intr, firmware_mode=firmware_mode)
        self.initialized = False

    def reset(self) -> None:
        self._inner.reset()
        self.initialized = self._inner.initialized

    def predict_roi(
        self,
        cue_uv: tuple[float, float] | None = None,
        half_size_px: int | None = None,
    ) -> tuple[int, int, int, int] | None:
        return self._inner.predict_roi(cue_uv=cue_uv, half_size_px=half_size_px)

    def update(
        self,
        detections: list[Detection],
        dt: float,
        omega_copter: np.ndarray,
        cue_uv: tuple[float, float] | None = None,
    ) -> TrackerOutput:
        out = self._inner.update(
            detections=detections, dt=dt, omega_copter=omega_copter, cue_uv=cue_uv
        )
        self.initialized = self._inner.initialized
        return out
