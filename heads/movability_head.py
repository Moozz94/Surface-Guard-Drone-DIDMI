"""Movability / Dynamic Flight-Envelope Limiter micro-head (pure NumPy baseline)."""
from __future__ import annotations

import numpy as np

from heads.contracts_heads import MovabilityEnvelope


class MovabilityHead:
    """Caps max horizontal speed, vertical speed, and tilt based on battery, wind, IGE, and RF interference."""

    def __init__(
        self,
        base_max_hspeed_mps: float = 4.0,
        base_max_vspeed_mps: float = 1.5,
        base_max_tilt_deg: float = 25.0,
    ) -> None:
        self.base_max_hspeed_mps = float(base_max_hspeed_mps)
        self.base_max_vspeed_mps = float(base_max_vspeed_mps)
        self.base_max_tilt_deg = float(base_max_tilt_deg)

    def predict(
        self,
        battery_pct: float,
        wind_mps: float = 0.0,
        ige_spray_risk: bool = False,
        rf_interference_score: float = 0.0,  # 0.0 (clean) .. 1.0 (heavy RF/GNSS interference)
    ) -> MovabilityEnvelope:
        scale = 1.0
        reasons = []

        if battery_pct < 15.0:
            scale *= 0.70
            reasons.append(f"low_batt({battery_pct:.0f}%)")
        if wind_mps > 6.0:
            scale *= float(np.clip(1.0 - (wind_mps - 6.0) * 0.05, 0.50, 1.0))
            reasons.append(f"wind({wind_mps:.1f}m/s)")
        if ige_spray_risk:
            scale *= 0.65
            reasons.append("ige_water_spray")
        if rf_interference_score > 0.30:
            scale *= float(np.clip(1.0 - rf_interference_score * 0.5, 0.45, 1.0))
            reasons.append(f"rf_interf({rf_interference_score:.2f})")

        scale = float(np.clip(scale, 0.25, 1.0))
        return MovabilityEnvelope(
            max_hspeed_mps=round(self.base_max_hspeed_mps * scale, 3),
            max_vspeed_mps=round(self.base_max_vspeed_mps * scale, 3),
            max_tilt_deg=round(self.base_max_tilt_deg * scale, 2),
            envelope_scale=round(scale, 3),
            reason="Nominal envelope." if not reasons else "Constrained by: " + ", ".join(reasons),
        )
