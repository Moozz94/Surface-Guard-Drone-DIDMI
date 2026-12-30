"""Typed I/O contracts for DIDMI Phase 5A split micro-heads (ENU / FLU frame, SI units)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from contracts import HazardZoneRecord, SurfaceType


@dataclass(frozen=True)
class LandingHeadOutput:
    """Output of heads/landing_head.py (Surface Guard)."""
    decision: str  # "SAFE_LAND" | "REJECT_HAZARD" | "PERCH_BRANCH" | "ESCALATE_LLM"
    surface_type: SurfaceType
    confidence: float
    hazard_warning: Optional[HazardZoneRecord] = None
    reason: str = ""


@dataclass(frozen=True)
class DirectionHeadOutput:
    """Output of heads/direction_head.py (ENU heading & corridor alignment)."""
    target_yaw_rad: float      # ENU yaw: 0 = +East, +pi/2 = +North
    desired_vx_mps: float      # Nominal horizontal velocity X (East)
    desired_vy_mps: float      # Nominal horizontal velocity Y (North)
    corridor_conf: float       # 0.0..1.0
    reason: str = ""


@dataclass(frozen=True)
class ManeuverHeadOutput:
    """Output of heads/maneuverability_head.py (local agile TTC obstacle avoidance, ENU/FLU)."""
    avoid_vx_mps: float
    avoid_vy_mps: float
    avoid_vz_mps: float        # +z is UP (climb)
    urgency: float             # 0.0 (clear) .. 1.0 (imminent collision)
    ttc_s: float               # Minimum estimated Time-to-Collision (s)
    reason: str = ""


@dataclass(frozen=True)
class MovabilityEnvelope:
    """Output of heads/movability_head.py (dynamic flight-envelope limiter)."""
    max_hspeed_mps: float
    max_vspeed_mps: float
    max_tilt_deg: float
    envelope_scale: float      # 0.25..1.0 overall conservatism factor
    reason: str = ""
