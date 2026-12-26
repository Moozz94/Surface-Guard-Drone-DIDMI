"""
Minimal flight-loop plug-in connecting Camera Capture, SurfaceDetector,
BatteryRTHGuard, and UI HUD. Drop into didmi-v1-sim later with zero core rewrites.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Optional, Tuple
import numpy as np

from contracts import DescentStage, GuardDecision, SurfaceType
from surface_detector import SurfaceDetector
from battery_rth_guard import BatteryRTHGuard, GuardConfig
from ui_hud import draw_hud_overlay, format_hud_text
from water_physics import (
    IGEAdvisory,
    VetoDecision,
    apply_safety_veto,
    estimate_ige_water_advisory,
)

CaptureFn = Callable[[], Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]
AdvisorFn = Callable[[np.ndarray], Tuple[SurfaceType, float]]


class SurfaceGuardModule:
    """Self-contained plug-in controller for the main flight loop."""

    def __init__(
        self,
        home_xyz: Tuple[float, float, float],
        cfg: Optional[GuardConfig] = None,
        advisor_fn: Optional[AdvisorFn] = None,
    ) -> None:
        self.detector = SurfaceDetector()
        self.guard = BatteryRTHGuard(home_xyz=home_xyz, cfg=cfg)
        self.advisor_fn = advisor_fn
        self.last_veto: Optional[VetoDecision] = None
        self.last_ige: Optional[IGEAdvisory] = None
        self._pending_rescan = False

    def step(
        self,
        dt: float,
        drone_xyz: Tuple[float, float, float],
        capture_fn: CaptureFn,
        imu_accel_norm: float = 9.81,
        render_frame_bgr: Optional[np.ndarray] = None,
        frame_dt_s: Optional[float] = None,
        meters_per_px: Optional[float] = None,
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

        report = self.detector.analyze_multiframe(
            rgbs, depths, nirs, drone_xyz[2], stage,
            dt_s=frame_dt_s, meters_per_px=meters_per_px,
        )

        # Non-negotiable advisory & veto gate (sharpness, ripple, depth, optional ML advisor)
        adv_label: Optional[SurfaceType] = None
        adv_conf = 0.0
        if self.advisor_fn is not None:
            try:
                adv_label, adv_conf = self.advisor_fn(rgbs[-1])
            except Exception:
                adv_label, adv_conf = SurfaceType.UNKNOWN, 0.0

        self.last_veto = apply_safety_veto(
            report,
            sharpness_var=report.sharpness_var,
            advisor_label=adv_label,
            advisor_conf=adv_conf,
            cfg=self.detector.water_cfg,
        )
        if self.last_veto.vetoed and report.is_solid:
            report = replace(
                report,
                surface_type=self.last_veto.final_surface,
                is_solid=False,
                safe_for_normal_land=False,
                safe_for_perch=False,
                perch_priority=0,
                solidity_score=0.0,
                reason=self.last_veto.reason,
            )

        self.last_ige = (
            estimate_ige_water_advisory(drone_xyz[2], self.detector.water_cfg)
            if report.surface_type == SurfaceType.WATER
            else None
        )

        decision = self.guard.update(dt, drone_xyz, report, imu_accel_norm)
        self._pending_rescan = decision.request_camera_rescan

        hud_frame = draw_hud_overlay(render_frame_bgr, decision.hud) if render_frame_bgr is not None else None
        return decision, hud_frame

    @staticmethod
    def hud_summary(decision: GuardDecision) -> str:
        return format_hud_text(decision.hud)
