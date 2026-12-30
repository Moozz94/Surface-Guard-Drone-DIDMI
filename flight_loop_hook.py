"""
Minimal flight-loop plug-in connecting Camera Capture, SurfaceDetector,
BatteryRTHGuard, and UI HUD. Drop into didmi-v1-sim later with zero core rewrites.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Callable, Optional, Tuple, Union
import numpy as np

from contracts import DescentStage, GuardDecision, SurfaceReport, SurfaceType
from decision_model import DecisionOutput, TinyDecisionMLP, extract_features
from smart_decision_model import (
    SmartDecisionGBDT,
    SmartDecisionMLP,
    SmartDecisionOutput,
    extract_smart_features,
)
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

_CANONICAL_7 = (
    SurfaceType.GLASS_GLARE,
    SurfaceType.LOOSE_CANOPY,
    SurfaceType.MUD_SWAMP,
    SurfaceType.SAFE_LAND,
    SurfaceType.SINKHOLE,
    SurfaceType.SOLID_BRANCH,
    SurfaceType.WATER,
)


class SurfaceGuardModule:
    """Self-contained plug-in controller for the main flight loop."""

    def __init__(
        self,
        home_xyz: Tuple[float, float, float],
        cfg: Optional[GuardConfig] = None,
        advisor_fn: Optional[AdvisorFn] = None,
        decision_mlp: Optional[TinyDecisionMLP] = None,
        smart_decision_model: Optional[Union[SmartDecisionMLP, SmartDecisionGBDT]] = None,
    ) -> None:
        self.detector = SurfaceDetector()
        self.guard = BatteryRTHGuard(home_xyz=home_xyz, cfg=cfg)
        self.advisor_fn = advisor_fn
        self.decision_mlp = decision_mlp
        self.smart_decision_model = smart_decision_model
        self.last_report: Optional[SurfaceReport] = None
        self.last_veto: Optional[VetoDecision] = None
        self.last_ige: Optional[IGEAdvisory] = None
        self.last_mlp_decision: Optional[DecisionOutput] = None
        self.last_smart_decision: Optional[SmartDecisionOutput] = None
        self.last_smart_features: Optional[np.ndarray] = None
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
        in_no_land_zone: bool = False,
        in_no_fly_zone: bool = False,
    ) -> Tuple[GuardDecision, Optional[np.ndarray]]:
        descending = self.guard.stage in (
            DescentStage.STAGE_1_SCREEN,
            DescentStage.STAGE_2_VERIFY,
            DescentStage.STAGE_3_SOLIDITY,
        )
        stage = self.detector.stage_for_altitude(drone_xyz[2], descending=descending)

        # Capture 4 frames when ripple FFT params are available on rescan or Stage 3 so FFT runs live
        wants_ripple_fft = (
            frame_dt_s is not None
            and meters_per_px is not None
            and (self._pending_rescan or stage == DescentStage.STAGE_3_SOLIDITY)
        )
        n_frames = 4 if wants_ripple_fft else (3 if self._pending_rescan else 1)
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
        adv_probs: Optional[np.ndarray] = None
        if self.advisor_fn is not None:
            try:
                owner = getattr(self.advisor_fn, "__self__", None)
                if (
                    owner is not None
                    and callable(getattr(owner, "predict_probs", None))
                    and getattr(self.advisor_fn, "__name__", "") == "predict"
                ):
                    adv_label, adv_conf, adv_probs = owner.predict_probs(rgbs[-1])
                else:
                    adv_label, adv_conf = self.advisor_fn(rgbs[-1])
            except Exception:
                adv_label, adv_conf = SurfaceType.UNKNOWN, 0.0

        self.last_veto = apply_safety_veto(
            report,
            sharpness_var=report.sharpness_var,
            ripple=self.detector.last_ripple,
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
        self.last_report = report

        self.last_ige = (
            estimate_ige_water_advisory(drone_xyz[2], self.detector.water_cfg)
            if report.surface_type == SurfaceType.WATER
            else None
        )

        decision = self.guard.update(dt, drone_xyz, report, imu_accel_norm)
        self._pending_rescan = decision.request_camera_rescan

        if self.decision_mlp is not None or self.smart_decision_model is not None:
            if adv_probs is None:
                adv_probs = np.full(7, 1.0 / 7.0, dtype=np.float32)
                if adv_label in _CANONICAL_7:
                    c = float(np.clip(adv_conf, 0.0, 1.0))
                    adv_probs.fill((1.0 - c) / 6.0)
                    adv_probs[_CANONICAL_7.index(adv_label)] = c
            ripple_flag = bool(self.detector.last_ripple and self.detector.last_ripple.ripple_detected)
        else:
            ripple_flag = False

        if self.decision_mlp is not None:
            feat = extract_features(
                adv_probs,
                depth_dropout=report.dropout_ratio,
                depth_porosity=report.porosity_ratio,
                depth_std_m=report.depth_std_m,
                slope_deg=report.slope_deg,
                sharpness_var=report.sharpness_var,
                ripple_detected=ripple_flag,
                nir_mean=report.nir_mean,
                battery_pct=decision.hud.battery_pct,
                rth_margin_pct=decision.hud.rth_battery_margin_pct,
            )
            self.last_mlp_decision = self.decision_mlp.predict(feat)
        else:
            self.last_mlp_decision = None

        if self.smart_decision_model is not None:
            s_feat = extract_smart_features(
                adv_probs,
                depth_dropout=report.dropout_ratio,
                depth_porosity=report.porosity_ratio,
                depth_std_m=report.depth_std_m,
                slope_deg=report.slope_deg,
                sharpness_var=report.sharpness_var,
                ripple_detected=ripple_flag,
                nir_mean=report.nir_mean,
                battery_pct=decision.hud.battery_pct,
                rth_margin_pct=decision.hud.rth_battery_margin_pct,
                in_no_land_zone=in_no_land_zone,
                in_no_fly_zone=in_no_fly_zone,
            )
            self.last_smart_features = s_feat
            # Hard outer gate stays authoritative (NFZ/NLZ, water/ripple, slope/dropout, RTH)
            self.last_smart_decision = self.smart_decision_model.predict(s_feat, enforce_hard_gate=True)
        else:
            self.last_smart_features = None
            self.last_smart_decision = None

        hud_frame = draw_hud_overlay(render_frame_bgr, decision.hud) if render_frame_bgr is not None else None
        return decision, hud_frame

    @staticmethod
    def hud_summary(decision: GuardDecision) -> str:
        return format_hud_text(decision.hud)
