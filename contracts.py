"""DIDMI Surface Guard — Lean Data Contracts (zero external deps beyond NumPy)."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple


class SurfaceType(str, Enum):
    SAFE_LAND = "SAFE_LAND"            # Priority 1: flat, solid dry surface
    SOLID_BRANCH = "SOLID_BRANCH"      # Priority 2: rigid wood branch (verified non-porous)
    UNSAFE_ROUGH = "UNSAFE_ROUGH"      # Priority 3: solid dry rough/sloped ground
    LOOSE_CANOPY = "LOOSE_CANOPY"      # REJECT: leafy canopy (fall-through risk)
    WATER = "WATER"                    # REJECT: water / propwash ripples
    GLASS_GLARE = "GLASS_GLARE"        # REJECT: specular glass / mirror
    MUD_SWAMP = "MUD_SWAMP"            # REJECT: wet mud / swamp
    SINKHOLE = "SINKHOLE"              # REJECT: concave pit / sinkhole
    UNKNOWN = "UNKNOWN"                # REJECT: occluded / unreliable reading


class DescentStage(str, Enum):
    CRUISE = "CRUISE"
    STAGE_1_SCREEN = "STAGE_1_SCREEN"
    STAGE_2_VERIFY = "STAGE_2_VERIFY"
    STAGE_3_SOLIDITY = "STAGE_3_SOLIDITY"  # Low-alt propwash & branch rigidity test
    FINAL_TOUCHDOWN = "FINAL_TOUCHDOWN"
    WAVE_OFF_CLIMB = "WAVE_OFF_CLIMB"


class AlertLevel(str, Enum):
    NOMINAL = "NOMINAL"
    PREDICTION_UNCERTAIN = "PREDICTION_UNCERTAIN"
    LOW_BATTERY_WARN = "LOW_BATTERY_WARN"
    RTH_ACTIVE = "RTH_ACTIVE"
    SAFE_LAND_DIVERT = "SAFE_LAND_DIVERT"
    CRITICAL_PERCH_SEARCH = "CRITICAL_PERCH_SEARCH"
    TERMINAL_PERCH = "TERMINAL_PERCH"


class LandingAction(str, Enum):
    CONTINUE_MISSION = "CONTINUE_MISSION"
    RESCAN_RECALCULATE = "RESCAN_RECALCULATE"
    TRANSIT_TO_SPOT = "TRANSIT_TO_SPOT"
    DESCEND_STAGE_1 = "DESCEND_STAGE_1"
    HOVER_STAGE_2_SCAN = "HOVER_STAGE_2_SCAN"
    DESCEND_STAGE_3_SOLIDITY = "DESCEND_STAGE_3_SOLIDITY"
    WAVE_OFF_CLIMB = "WAVE_OFF_CLIMB"
    EMERGENCY_PERCH_DESCENT = "EMERGENCY_PERCH_DESCENT"
    CUT_MOTORS_DISARM = "CUT_MOTORS_DISARM"


@dataclass(frozen=True)
class VelocityCmd:
    vx: float
    vy: float
    vz: float
    yaw_rate: float
    source: str = "SURFACE_GUARD"


@dataclass(frozen=True)
class SurfaceReport:
    surface_type: SurfaceType
    stage: DescentStage
    confidence: float
    is_solid: bool
    safe_for_normal_land: bool
    safe_for_perch: bool
    perch_priority: int                    # 3=SAFE_LAND, 2=SOLID_BRANCH, 1=ROUGH, 0=UNSAFE
    solidity_score: float                  # 0.0..1.0 rigidity & structural continuity
    target_offset_xy: Tuple[float, float]  # Normalized [-1, 1] centering cue to solid branch/spot
    dropout_ratio: float
    porosity_ratio: float                  # Fraction of deep fall-through gaps
    reason: str = ""
    sharpness_var: float = 0.0
    water_depth_est_m: Optional[float] = None
    water_depth_regime: str = "NONE"
    depth_std_m: float = 0.0
    slope_deg: float = 0.0
    nir_mean: float = 0.5


@dataclass
class SpotRecord:
    xyz: Tuple[float, float, float]
    surface_type: SurfaceType
    priority: int
    solidity_score: float
    timestamp_s: float


@dataclass(frozen=True)
class HazardZoneRecord:
    """Shareable hazard warning for Operator HUD, offline map overlay, and swarm."""
    xyz: Tuple[float, float, float]
    radius_m: float
    surface_type: SurfaceType
    confidence: float
    timestamp_s: float
    reason: str = ""


@dataclass(frozen=True)
class TelemetryHUDData:
    """Exact telemetry snapshot for the Operator UI & RTH display."""
    battery_pct: float
    remaining_flight_s: float
    surface_type: SurfaceType
    is_solid: bool
    stage: DescentStage
    alert_level: AlertLevel
    prediction_reliable: bool
    rescan_triggered: bool
    # Nearest viable landing spot metrics
    nearest_spot_dist_m: Optional[float]
    time_to_land_s: Optional[float]
    battery_needed_land_pct: Optional[float]
    # Return-to-Home (RTH) metrics
    rth_dist_m: float
    rth_time_s: float
    rth_battery_needed_pct: float
    rth_battery_margin_pct: float
    status_message: str
    rth_possible: bool = True
    pilot_pickup_required: bool = False
    pickup_target_xyz: Optional[Tuple[float, float, float]] = None


@dataclass(frozen=True)
class GuardDecision:
    action: LandingAction
    override_active: bool
    target_xyz: Optional[Tuple[float, float, float]]
    cmd: Optional[VelocityCmd]
    request_camera_rescan: bool
    hud: TelemetryHUDData
    pickup_xyz: Optional[Tuple[float, float, float]] = None
    hazard_warning: Optional[HazardZoneRecord] = None
