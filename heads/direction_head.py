"""Direction / Corridor Alignment micro-head (ENU frame, pure NumPy baseline)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

from heads.contracts_heads import DirectionHeadOutput


class DirectionHead:
    """Computes nominal ENU heading & horizontal velocity toward goal with offline map water bias."""

    def __init__(self, cruise_speed_mps: float = 2.5, arrival_radius_m: float = 0.5) -> None:
        self.cruise_speed_mps = float(cruise_speed_mps)
        self.arrival_radius_m = float(arrival_radius_m)

    def predict(
        self,
        drone_xyz: Tuple[float, float, float],
        goal_xyz: Tuple[float, float, float],
        map_water_prior: bool = False,
        nearest_clearing_xyz: Optional[Tuple[float, float, float]] = None,
    ) -> DirectionHeadOutput:
        target = nearest_clearing_xyz if (map_water_prior and nearest_clearing_xyz is not None) else goal_xyz
        dx = target[0] - drone_xyz[0]
        dy = target[1] - drone_xyz[1]
        dist = math.hypot(dx, dy)

        if dist <= self.arrival_radius_m:
            return DirectionHeadOutput(
                target_yaw_rad=0.0,
                desired_vx_mps=0.0,
                desired_vy_mps=0.0,
                corridor_conf=1.0,
                reason="Within goal arrival radius.",
            )

        yaw = math.atan2(dy, dx)
        speed = min(self.cruise_speed_mps, max(0.4, dist))
        vx = (dx / dist) * speed
        vy = (dy / dist) * speed
        conf = 0.75 if map_water_prior else 0.95
        why = (
            f"Map water prior active; biasing toward clearing ({target[0]:.1f}, {target[1]:.1f})."
            if map_water_prior and nearest_clearing_xyz is not None
            else f"Tracking goal ({goal_xyz[0]:.1f}, {goal_xyz[1]:.1f}), dist={dist:.1f}m."
        )
        return DirectionHeadOutput(
            target_yaw_rad=yaw,
            desired_vx_mps=vx,
            desired_vy_mps=vy,
            corridor_conf=conf,
            reason=why,
        )
