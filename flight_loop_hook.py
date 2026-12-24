"""
Minimal flight-loop plug-in connecting Camera Capture, SurfaceDetector,
BatteryRTHGuard, and UI HUD. Drop into didmi-v1-sim later with zero core rewrites.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple
import numpy as np

from contracts import DescentStage, GuardDecision
from surface_detector import SurfaceDetector
from battery_rth_guard import BatteryRTHGuard, GuardConfig
from ui_hud import draw_hud_overlay, format_hud_text

CaptureFn = Callable[[], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]


class SurfaceGuardModule:
    """Self-contained plug-in controller for the main flight loop."""

    def __init__(self, home_xyz: Tuple[float, float, float], cfg: Optional[GuardConfig] = None) -> None:
        self.detector = SurfaceDetector()
        self.guard = BatteryRTHGuard(home_xyz=home_xyz, cfg=cfg)
        self._pending_rescan = False

    def step(
        self,
        dt: float,
        drone_xyz: Tuple[float, float, float],
        capture_fn: CaptureFn,
        imu_accel_norm: float = 9.81,
        render_frame_bgr: Optional[np.ndarray] = None,
    ) -> Tuple[GuardDecision, Optional[np.ndarray]]:
        descending = self.guard.stage in (
            DescentStage.STAGE_1_SCREEN,
            DescentStage.STAGE_2_VERIFY,
            DescentStage.STAGE_3_SOLIDITY,
        )
        stage = self.detector.stage_for_altitude(drone_xyz[2], descending=descending)

        # If previous 1% drop or uncertain reading requested a recalculation, capture & fuse 3 frames
        n_frames = 3 if self._pending_rescan else 1
        rgbs, depths, nirs = [], [], []
        for _ in range(n_frames):
            rgb, depth, nir = capture_fn()
            rgbs.append(rgb)
            depths.append(depth)
            nirs.append(nir)

        report = self.detector.analyze_multiframe(rgbs, depths, nirs, drone_xyz[2], stage)
        decision = self.guard.update(dt, drone_xyz, report, imu_accel_norm)
        self._pending_rescan = decision.request_camera_rescan

        hud_frame = draw_hud_overlay(render_frame_bgr, decision.hud) if render_frame_bgr is not None else None
        return decision, hud_frame

    @staticmethod
    def hud_summary(decision: GuardDecision) -> str:
        return format_hud_text(decision.hud)
