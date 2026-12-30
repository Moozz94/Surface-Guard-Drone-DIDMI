"""Maneuverability / Local Agile Obstacle Avoidance micro-head (FLU frame, pure NumPy baseline)."""
from __future__ import annotations

import math
import numpy as np

from heads.contracts_heads import ManeuverHeadOutput


class ManeuverabilityHead:
    """Evaluates L/C/R depth clearance sectors and oncoming TTC to emit reactive FLU avoidance vectors."""

    def __init__(
        self,
        safe_clearance_m: float = 2.5,
        critical_ttc_s: float = 2.5,
        avoid_speed_mps: float = 2.0,
    ) -> None:
        self.safe_clearance_m = float(safe_clearance_m)
        self.critical_ttc_s = float(critical_ttc_s)
        self.avoid_speed_mps = float(avoid_speed_mps)

    def predict(
        self,
        left_clear_m: float,
        center_clear_m: float,
        right_clear_m: float,
        closing_speed_mps: float = 0.0,
    ) -> ManeuverHeadOutput:
        if not all(math.isfinite(v) for v in (left_clear_m, center_clear_m, right_clear_m, closing_speed_mps)):
            return ManeuverHeadOutput(
                avoid_vx_mps=-0.5 * self.avoid_speed_mps,
                avoid_vy_mps=0.0,
                avoid_vz_mps=1.2,
                urgency=1.0,
                ttc_s=0.0,
                reason="Non-finite clearance input -> fail-safe brake & CLIMB.",
            )

        min_clear = float(min(left_clear_m, center_clear_m, right_clear_m))
        ttc_s = min_clear / max(0.1, float(closing_speed_mps)) if closing_speed_mps > 0.1 else 99.0

        # Clear path
        if center_clear_m >= self.safe_clearance_m and ttc_s > self.critical_ttc_s:
            return ManeuverHeadOutput(
                avoid_vx_mps=0.0,
                avoid_vy_mps=0.0,
                avoid_vz_mps=0.0,
                urgency=0.0,
                ttc_s=ttc_s,
                reason="Forward corridor clear.",
            )

        # Compute urgency [0..1]
        u_dist = float(np.clip(1.0 - (center_clear_m / max(0.1, self.safe_clearance_m)), 0.0, 1.0))
        u_ttc = float(np.clip(1.0 - (ttc_s / max(0.1, self.critical_ttc_s)), 0.0, 1.0))
        urgency = max(u_dist, u_ttc)

        # Steer toward more open lateral side (FLU: +vy is Left, -vy is Right), or climb if boxed in
        if left_clear_m > right_clear_m + 0.35 and left_clear_m > 1.2:
            vy = self.avoid_speed_mps * urgency
            vz = 0.0
            why = f"Obstacle ahead ({center_clear_m:.1f}m, TTC={ttc_s:.1f}s) -> dodge LEFT."
        elif right_clear_m > left_clear_m + 0.35 and right_clear_m > 1.2:
            vy = -self.avoid_speed_mps * urgency
            vz = 0.0
            why = f"Obstacle ahead ({center_clear_m:.1f}m, TTC={ttc_s:.1f}s) -> dodge RIGHT."
        else:
            vy = 0.0
            vz = 1.2 * urgency  # +z is UP (climb clear)
            why = f"Boxed in (L={left_clear_m:.1f}m, C={center_clear_m:.1f}m, R={right_clear_m:.1f}m) -> CLIMB."

        vx = -0.5 * self.avoid_speed_mps * urgency  # Brake
        return ManeuverHeadOutput(
            avoid_vx_mps=vx,
            avoid_vy_mps=vy,
            avoid_vz_mps=vz,
            urgency=urgency,
            ttc_s=ttc_s,
            reason=why,
        )
