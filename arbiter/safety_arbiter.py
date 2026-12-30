"""
Single Non-Negotiable Deterministic Safety Arbiter (ENU / FLU).
TODO(rotate): Assumes yaw-aligned ENU/FLU baseline; rotate body FLU vectors by yaw quaternion
when connecting MAVLink/ROS 2 attitude.

Priority Order:
  0. Head-Unit Manual NO_FLY_ZONE keep-out (repels drone out of restricted airspace)
  1. BatteryRTHGuard override (Wave-off / RTH / Divert / Emergency Perch / Disarm;
     blocks descent inside NO_LAND_ZONE)
  2. ManeuverabilityHead high-urgency collision avoidance (urgency >= 0.5)
  3. DirectionHead nominal corridor guidance blended with low-urgency avoidance
  4. MovabilityEnvelope hard clamping on all output velocities
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

from contracts import GuardDecision, LandingAction, VelocityCmd
from heads.contracts_heads import (
    DirectionHeadOutput,
    LandingHeadOutput,
    ManeuverHeadOutput,
    MovabilityEnvelope,
)

if TYPE_CHECKING:
    from offline_map_prior import MapPriorResult


class SafetyArbiter:
    """Deterministic command mixer and flight-envelope enforcer."""

    def arbitrate(
        self,
        guard_decision: GuardDecision,
        landing: LandingHeadOutput,
        direction: DirectionHeadOutput,
        maneuver: ManeuverHeadOutput,
        envelope: MovabilityEnvelope,
        map_prior: Optional["MapPriorResult"] = None,
    ) -> VelocityCmd:
        # Disarm always stays zeroed
        if guard_decision.override_active and guard_decision.action == LandingAction.CUT_MOTORS_DISARM:
            return VelocityCmd(0.0, 0.0, 0.0, 0.0, source="ARBITER_DISARM")

        # Priority 0: Head-Unit Manual NO_FLY_ZONE keep-out
        if map_prior is not None and map_prior.in_no_fly_zone:
            rx, ry = map_prior.nfz_repulsion_xy
            escape_speed = max(1.0, envelope.max_hspeed_mps * 0.75)
            vz = max(0.0, maneuver.avoid_vz_mps)  # Never descend inside NFZ
            return self._clamp(
                rx * escape_speed,
                ry * escape_speed,
                vz,
                0.0,
                envelope,
                source="ARBITER_NFZ_KEEP_OUT",
            )

        in_nlz = map_prior is not None and map_prior.in_no_land_zone

        # Priority 1: Hard Battery/Surface Guard override
        if guard_decision.override_active and guard_decision.cmd is not None:
            vz = max(0.0, guard_decision.cmd.vz) if in_nlz else guard_decision.cmd.vz
            if maneuver.urgency >= 0.75 and guard_decision.action == LandingAction.TRANSIT_TO_SPOT:
                vx = maneuver.avoid_vx_mps
                vy = maneuver.avoid_vy_mps
                vz = max(vz, maneuver.avoid_vz_mps)
                return self._clamp(vx, vy, vz, 0.0, envelope, source="ARBITER_GUARD_AVOID")
            return self._clamp(
                guard_decision.cmd.vx,
                guard_decision.cmd.vy,
                vz,
                guard_decision.cmd.yaw_rate,
                envelope,
                source="ARBITER_GUARD",
            )

        # Priority 2: High-urgency reactive collision avoidance
        if maneuver.urgency >= 0.50:
            vz = max(0.0, maneuver.avoid_vz_mps) if in_nlz else maneuver.avoid_vz_mps
            return self._clamp(
                maneuver.avoid_vx_mps,
                maneuver.avoid_vy_mps,
                vz,
                0.0,
                envelope,
                source="ARBITER_MANEUVER",
            )

        # Priority 3: Nominal direction guidance + mild avoidance blend
        w = maneuver.urgency  # 0.0 .. <0.5
        vx = (1.0 - w) * direction.desired_vx_mps + w * maneuver.avoid_vx_mps
        vy = (1.0 - w) * direction.desired_vy_mps + w * maneuver.avoid_vy_mps
        vz = maneuver.avoid_vz_mps

        # Never descend into a rejected hazard or manual NO_LAND_ZONE
        if (landing.decision == "REJECT_HAZARD" or in_nlz) and vz < 0.0:
            vz = 0.0

        return self._clamp(vx, vy, vz, 0.0, envelope, source="ARBITER_NOMINAL")

    @staticmethod
    def _clamp(
        vx: float,
        vy: float,
        vz: float,
        yaw_rate: float,
        env: MovabilityEnvelope,
        source: str,
    ) -> VelocityCmd:
        hspeed = math.hypot(vx, vy)
        if hspeed > env.max_hspeed_mps and hspeed > 1e-6:
            ratio = env.max_hspeed_mps / hspeed
            vx *= ratio
            vy *= ratio
        vz = max(-env.max_vspeed_mps, min(env.max_vspeed_mps, vz))
        return VelocityCmd(
            vx=round(vx, 4),
            vy=round(vy, 4),
            vz=round(vz, 4),
            yaw_rate=round(yaw_rate, 4),
            source=source,
        )
