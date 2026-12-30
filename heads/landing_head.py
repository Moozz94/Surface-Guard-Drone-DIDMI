"""Landing / Surface Guard micro-head wrapping SurfaceReport + VetoDecision + Head-Unit NFZ/NLZ."""
from __future__ import annotations

from typing import Optional, Union
import numpy as np

from contracts import HazardZoneRecord, SurfaceReport, SurfaceType
from heads.contracts_heads import LandingHeadOutput
from smart_decision_model import SmartDecisionGBDT, SmartDecisionMLP
from water_physics import VetoDecision


class LandingHead:
    """Specialized Surface Guard decision head (always subordinate to NFZ/NLZ & hard physics vetoes)."""

    def __init__(
        self,
        smart_decision_model: Optional[Union[SmartDecisionMLP, SmartDecisionGBDT]] = None,
    ) -> None:
        self.smart_decision_model = smart_decision_model

    def predict(
        self,
        report: SurfaceReport,
        veto: VetoDecision,
        battery_pct: float,
        hazard_warning: Optional[HazardZoneRecord] = None,
        in_no_land_zone: bool = False,
        in_no_fly_zone: bool = False,
        smart_features: Optional[np.ndarray] = None,
    ) -> LandingHeadOutput:
        # 0. Head-Unit manual No-Fly / No-Land Zone always blocks landing & perching
        if in_no_fly_zone:
            return LandingHeadOutput(
                decision="REJECT_HAZARD",
                surface_type=report.surface_type,
                confidence=1.0,
                hazard_warning=hazard_warning,
                reason="Head-Unit manual NO_FLY_ZONE: flight and landing strictly forbidden.",
            )
        if in_no_land_zone:
            return LandingHeadOutput(
                decision="REJECT_HAZARD",
                surface_type=report.surface_type,
                confidence=1.0,
                hazard_warning=hazard_warning,
                reason="Head-Unit manual NO_LAND_ZONE: fly-over allowed, landing strictly forbidden.",
            )

        # 1. Hard physics/ripple/sharpness veto always wins (cannot be overridden by ML)
        if veto.vetoed:
            if veto.veto_source in ("SHARPNESS", "LOW_CONF", "DISAGREE"):
                return LandingHeadOutput(
                    decision="ESCALATE_LLM",
                    surface_type=veto.final_surface,
                    confidence=report.confidence,
                    hazard_warning=hazard_warning,
                    reason=f"Uncertain/conflicting reading ({veto.veto_source}): {veto.reason}",
                )
            return LandingHeadOutput(
                decision="REJECT_HAZARD",
                surface_type=veto.final_surface,
                confidence=report.confidence,
                hazard_warning=hazard_warning,
                reason=veto.reason,
            )

        # 1b. Optional fast ML decision advisor (may ONLY veto or escalate; never upgrades unsafe surfaces)
        if self.smart_decision_model is not None and smart_features is not None:
            ml = self.smart_decision_model.predict(smart_features, enforce_hard_gate=True)
            if ml.action in ("ABORT_WATER", "REJECT_HAZARD"):
                return LandingHeadOutput(
                    decision="REJECT_HAZARD",
                    surface_type=SurfaceType.WATER if ml.action == "ABORT_WATER" else report.surface_type,
                    confidence=ml.confidence,
                    hazard_warning=hazard_warning,
                    reason=f"SmartDecision {ml.action} ({ml.confidence:.2f}) vetoed landing.",
                )
            if ml.action in ("ESCALATE_UNCERTAIN", "HOLD", "DIVERT_PICKUP") and veto.verdict == "ALLOW_LAND":
                return LandingHeadOutput(
                    decision="ESCALATE_LLM",
                    surface_type=report.surface_type,
                    confidence=ml.confidence,
                    hazard_warning=hazard_warning,
                    reason=f"SmartDecision {ml.action} ({ml.confidence:.2f}) downgraded SAFE_LAND.",
                )
            if (
                ml.action == "LAND_OK"
                and veto.verdict == "ALLOW_LAND"
                and report.surface_type == SurfaceType.SAFE_LAND
            ):
                return LandingHeadOutput(
                    decision="SAFE_LAND",
                    surface_type=SurfaceType.SAFE_LAND,
                    confidence=min(report.confidence, ml.confidence),
                    hazard_warning=None,
                    reason=f"Solid flat SAFE_LAND verified (SmartDecision LAND_OK {ml.confidence:.2f}).",
                )
            if (
                ml.action == "EMERGENCY_PERCH"
                and veto.verdict == "ALLOW_PERCH_ONLY"
                and battery_pct <= 3.0
                and report.safe_for_perch
            ):
                return LandingHeadOutput(
                    decision="PERCH_BRANCH",
                    surface_type=report.surface_type,
                    confidence=min(report.confidence, ml.confidence),
                    hazard_warning=None,
                    reason=f"Critical battery ({battery_pct:.1f}%): SmartDecision perch on {report.surface_type.value}.",
                )

        # 2. Cleared normal landing (uses VetoDecision.verdict)
        if veto.verdict == "ALLOW_LAND" and report.surface_type == SurfaceType.SAFE_LAND:
            return LandingHeadOutput(
                decision="SAFE_LAND",
                surface_type=SurfaceType.SAFE_LAND,
                confidence=report.confidence,
                hazard_warning=None,
                reason="Solid flat SAFE_LAND verified.",
            )

        # 3. Emergency perch only (<= 3% battery on SOLID_BRANCH / UNSAFE_ROUGH)
        if veto.verdict == "ALLOW_PERCH_ONLY" and battery_pct <= 3.0 and report.safe_for_perch:
            return LandingHeadOutput(
                decision="PERCH_BRANCH",
                surface_type=report.surface_type,
                confidence=report.confidence,
                hazard_warning=None,
                reason=f"Critical battery ({battery_pct:.1f}%): emergency perch on {report.surface_type.value}.",
            )

        # 4. Non-emergency over perch-only terrain -> reject normal landing
        return LandingHeadOutput(
            decision="REJECT_HAZARD",
            surface_type=report.surface_type,
            confidence=report.confidence,
            hazard_warning=hazard_warning,
            reason=f"{report.surface_type.value} not cleared for normal landing at {battery_pct:.1f}% battery.",
        )
