# DIDMI Surface Guard — Phase 5 Execution Plan & Drop-In Code

> **Target Runner:** Antigravity
> **Repo Root:** `didmi-surface-guard/`
> **Prerequisite:** Phases 1–4 complete.

---

## 0. Direct Answers to Your 4 Questions

1. **Scope:** Proceed with **Phase 5A** (4 split micro-heads + `SafetyArbiter`), **Phase 5B** (offline map prior engine), and **Phase 5D** (repo hygiene). Do **not** run Phase 5C GPU training/QAT locally on the GTX 960M — only ensure existing Phase 5C scripts remain syntactically valid on CPU.
2. **Coordinate Frame & Contracts (5A):** Standardize on **ENU (East-North-Up) / FLU (Forward-Left-Up)** (`+z` is UP, `vz > 0` climbs, `vz < 0` descends, `yaw_rate > 0` is counter-clockwise) to match existing `battery_rth_guard.py`, `contracts.py`, and PyBullet (`didmi-v1-sim`). Implement the 3 new heads as **pure-NumPy micro-models with deterministic rule-based baselines** and a clean interface ready for future distilled weights (no heavy training scripts needed now).
3. **Offline Map Source (5B):** Build `offline_map_prior.py` with a **clean loader interface + a built-in synthetic corridor test fixture** (pre-mapped water polygon, clearing, and synthetic `int16` DEM elevation grid) plus two-way `mission_hazards_overlay.jsonl` persistence.
4. **Repo Hygiene (5D):**
   - **Yes**, quarantine `models/v0.1-mobilenetv3-small/surface_guard_mobilenetv3_small_int8.onnx` into `delete/` (soft-delete) if it exists.
   - **Yes**, update `.gitignore` (add `delete/`, keep `models/`, `runs/`, `__pycache__/`, `*.pt`, `*.onnx`, and replace any broad `*token*` pattern with `token.json`, `*.token`, `.hf_token`) and update `README.md`.
   - **Yes**, install `pytest` inside a local `.venv` (if not already present) and run the full test suite.

---

## Phase 5A — 4 Split Micro-Heads + Deterministic Safety Arbiter (ENU/FLU)

Create the following files:
- `heads/__init__.py`
- `heads/contracts_heads.py`
- `heads/landing_head.py`
- `heads/direction_head.py`
- `heads/maneuverability_head.py`
- `heads/movability_head.py`
- `arbiter/__init__.py`
- `arbiter/safety_arbiter.py`

### 1. `heads/contracts_heads.py`

```python
"""Typed I/O contracts for DIDMI Phase 5A split micro-heads (ENU / FLU frame, SI units)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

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
    envelope_scale: float      # 0.2..1.0 overall conservatism factor
    reason: str = ""
```

### 2. `heads/landing_head.py`

```python
"""Landing / Surface Guard micro-head wrapping SurfaceReport + VetoDecision + optional TinyDecisionMLP."""
from __future__ import annotations

from typing import Optional

from contracts import HazardZoneRecord, SurfaceReport, SurfaceType
from heads.contracts_heads import LandingHeadOutput
from water_physics import VetoDecision


class LandingHead:
    """Specialized Surface Guard decision head (always subordinate to hard physics vetoes)."""

    def predict(
        self,
        report: SurfaceReport,
        veto: VetoDecision,
        battery_pct: float,
        hazard_warning: Optional[HazardZoneRecord] = None,
    ) -> LandingHeadOutput:
        # 1. Hard physics/ripple/sharpness veto always wins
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

        # 2. Cleared normal landing
        if veto.decision == "ALLOW_LAND" and report.surface_type == SurfaceType.SAFE_LAND:
            return LandingHeadOutput(
                decision="SAFE_LAND",
                surface_type=SurfaceType.SAFE_LAND,
                confidence=report.confidence,
                hazard_warning=None,
                reason="Solid flat SAFE_LAND verified.",
            )

        # 3. Emergency perch only (<= 3% battery on SOLID_BRANCH / UNSAFE_ROUGH)
        if veto.decision == "ALLOW_PERCH_ONLY" and battery_pct <= 3.0 and report.safe_for_perch:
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
```

### 3. `heads/direction_head.py`

```python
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
```

### 4. `heads/maneuverability_head.py`

```python
"""Maneuverability / Local Agile Obstacle Avoidance micro-head (ENU/FLU, pure NumPy baseline)."""
from __future__ import annotations

import numpy as np

from heads.contracts_heads import ManeuverHeadOutput


class ManeuverabilityHead:
    """Evaluates L/C/R depth clearance sectors and oncoming TTC to emit reactive avoidance vectors."""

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
```

### 5. `heads/movability_head.py`

```python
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
        rf_interference_score: float = 0.0,  # 0.0 (clean) .. 1.0 (heavy jamming/spoofing)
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
```

### 6. `heads/__init__.py`

```python
from heads.contracts_heads import (
    DirectionHeadOutput,
    LandingHeadOutput,
    ManeuverHeadOutput,
    MovabilityEnvelope,
)
from heads.direction_head import DirectionHead
from heads.landing_head import LandingHead
from heads.maneuverability_head import ManeuverabilityHead
from heads.movability_head import MovabilityHead

__all__ = [
    "DirectionHead",
    "DirectionHeadOutput",
    "LandingHead",
    "LandingHeadOutput",
    "ManeuverHeadOutput",
    "ManeuverabilityHead",
    "MovabilityEnvelope",
    "MovabilityHead",
]
```

### 7. `arbiter/safety_arbiter.py` & `arbiter/__init__.py`

```python
"""
Single Non-Negotiable Deterministic Safety Arbiter (ENU / FLU).
Mixes outputs from the 4 micro-heads + BatteryRTHGuard so models can never fight each other.
Priority Order:
  1. BatteryRTHGuard override (Wave-off / RTH / Divert / Emergency Perch / Disarm)
  2. ManeuverabilityHead high-urgency collision avoidance (urgency >= 0.5)
  3. DirectionHead nominal corridor guidance blended with low-urgency avoidance
  4. MovabilityEnvelope hard clamping on all output velocities
"""
from __future__ import annotations

import math
from typing import Optional

from contracts import GuardDecision, LandingAction, VelocityCmd
from heads.contracts_heads import (
    DirectionHeadOutput,
    LandingHeadOutput,
    ManeuverHeadOutput,
    MovabilityEnvelope,
)


class SafetyArbiter:
    """Deterministic command mixer and flight-envelope enforcer."""

    def arbitrate(
        self,
        guard_decision: GuardDecision,
        landing: LandingHeadOutput,
        direction: DirectionHeadOutput,
        maneuver: ManeuverHeadOutput,
        envelope: MovabilityEnvelope,
    ) -> VelocityCmd:
        # Priority 1: Hard Battery/Surface Guard override (except disarm which is already zero)
        if guard_decision.override_active and guard_decision.cmd is not None:
            if guard_decision.action == LandingAction.CUT_MOTORS_DISARM:
                return VelocityCmd(0.0, 0.0, 0.0, 0.0, source="ARBITER_DISARM")
            # Even during transit/divert, let critical obstacle avoidance superpose if imminent
            if maneuver.urgency >= 0.75 and guard_decision.action == LandingAction.TRANSIT_TO_SPOT:
                vx = maneuver.avoid_vx_mps
                vy = maneuver.avoid_vy_mps
                vz = max(guard_decision.cmd.vz, maneuver.avoid_vz_mps)
                return self._clamp(vx, vy, vz, 0.0, envelope, source="ARBITER_GUARD_AVOID")
            return self._clamp(
                guard_decision.cmd.vx,
                guard_decision.cmd.vy,
                guard_decision.cmd.vz,
                guard_decision.cmd.yaw_rate,
                envelope,
                source="ARBITER_GUARD",
            )

        # Priority 2: High-urgency reactive collision avoidance
        if maneuver.urgency >= 0.50:
            return self._clamp(
                maneuver.avoid_vx_mps,
                maneuver.avoid_vy_mps,
                maneuver.avoid_vz_mps,
                0.0,
                envelope,
                source="ARBITER_MANEUVER",
            )

        # Priority 3: Nominal direction guidance + mild avoidance blend
        w = maneuver.urgency  # 0.0 .. <0.5
        vx = (1.0 - w) * direction.desired_vx_mps + w * maneuver.avoid_vx_mps
        vy = (1.0 - w) * direction.desired_vy_mps + w * maneuver.avoid_vy_mps
        vz = maneuver.avoid_vz_mps

        # Never descend into a rejected hazard during cruise
        if landing.decision == "REJECT_HAZARD" and vz < 0.0:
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
```

Create `arbiter/__init__.py`:

```python
from arbiter.safety_arbiter import SafetyArbiter

__all__ = ["SafetyArbiter"]
```

---

## Phase 5B — Offline Open Map Data Engine (`offline_map_prior.py`)

Create `offline_map_prior.py` in the repo root with:
- Clean loader interface supporting classical spatial compression (`int16` DEM elevation tiles in cm + corridor polygon/circle water & clearing zones).
- Built-in `OfflineMapPrior.synthetic_corridor()` fixture for local testing without external tiles.
- Two-way integration:
  1. `query(x, y) -> MapPriorResult` (pre-flight prior -> Surface Guard / DirectionHead).
  2. `record_hazard_overlay(rec)` & `save_overlay_jsonl(path)` / `load_overlay_jsonl(path)` (in-flight Surface Guard -> Map overlay).

```python
"""
Offline Open Map Prior Engine (Classical Spatial Compression + Dynamic Hazard Overlay).
Never applies 1-bit weight quantization to coordinates or heightmaps; uses int16 DEM tiles
(centimeter elevation) + compact vector/circle corridor zones.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from contracts import HazardZoneRecord, SurfaceType


@dataclass(frozen=True)
class MapZone:
    name: str
    kind: str  # "WATER" | "CLEARING" | "OBSTACLE"
    center_xy: Tuple[float, float]
    radius_m: float


@dataclass(frozen=True)
class MapPriorResult:
    map_water_prior: bool
    nearest_water_dist_m: float
    nearest_clearing_xyz: Optional[Tuple[float, float, float]]
    terrain_slope_prior_deg: float
    offline_map_zone: str  # "WATER" | "CLEARING" | "OPEN_CORRIDOR" | "HAZARD_OVERLAY"


class OfflineMapPrior:
    """Two-way offline corridor map prior + in-flight hazard overlay."""

    def __init__(
        self,
        zones: Optional[List[MapZone]] = None,
        dem_cm: Optional[np.ndarray] = None,
        dem_origin_xy: Tuple[float, float] = (0.0, 0.0),
        dem_resolution_m: float = 1.0,
    ) -> None:
        self.zones: List[MapZone] = list(zones or [])
        self.dem_cm: Optional[np.ndarray] = dem_cm  # int16 elevation in centimeters
        self.dem_origin_xy = dem_origin_xy
        self.dem_resolution_m = float(dem_resolution_m)
        self.hazard_overlay: List[HazardZoneRecord] = []

    @classmethod
    def synthetic_corridor(cls) -> "OfflineMapPrior":
        """Built-in synthetic corridor fixture (50m x 50m) for local CPU testing."""
        zones = [
            MapZone("pond_alpha", "WATER", center_xy=(15.0, 5.0), radius_m=4.5),
            MapZone("clearing_home", "CLEARING", center_xy=(0.0, 0.0), radius_m=3.0),
            MapZone("clearing_east", "CLEARING", center_xy=(30.0, 0.0), radius_m=4.0),
        ]
        # Flat int16 DEM (0 cm) with a gentle hill in the NE corner
        dem_cm = np.zeros((50, 50), dtype=np.int16)
        for r in range(30, 50):
            dem_cm[r, 30:50] = int((r - 30) * 18)  # ~10 deg slope
        return cls(zones=zones, dem_cm=dem_cm, dem_origin_xy=(-5.0, -25.0), dem_resolution_m=1.0)

    def query(self, x: float, y: float) -> MapPriorResult:
        water_prior = False
        min_water_dist = 999.0
        zone_label = "OPEN_CORRIDOR"

        for z in self.zones:
            d_edge = math.hypot(x - z.center_xy[0], y - z.center_xy[1]) - z.radius_m
            if z.kind == "WATER":
                min_water_dist = min(min_water_dist, max(0.0, d_edge))
                if d_edge <= 0.0:
                    water_prior = True
                    zone_label = "WATER"
            elif z.kind == "CLEARING" and d_edge <= 0.0 and zone_label == "OPEN_CORRIDOR":
                zone_label = "CLEARING"

        # Check dynamic in-flight hazard overlay
        for hz in self.hazard_overlay:
            if math.hypot(x - hz.xyz[0], y - hz.xyz[1]) <= hz.radius_m:
                if hz.surface_type == SurfaceType.WATER:
                    water_prior = True
                    min_water_dist = 0.0
                zone_label = "HAZARD_OVERLAY"

        # Nearest clearing
        clearings = [z for z in self.zones if z.kind == "CLEARING"]
        nearest_clearing = None
        if clearings:
            best_c = min(clearings, key=lambda c: math.hypot(x - c.center_xy[0], y - c.center_xy[1]))
            nearest_clearing = (best_c.center_xy[0], best_c.center_xy[1], 0.0)

        slope_deg = self._sample_dem_slope_deg(x, y)
        return MapPriorResult(
            map_water_prior=water_prior,
            nearest_water_dist_m=round(min_water_dist, 2),
            nearest_clearing_xyz=nearest_clearing,
            terrain_slope_prior_deg=round(slope_deg, 2),
            offline_map_zone=zone_label,
        )

    def _sample_dem_slope_deg(self, x: float, y: float) -> float:
        if self.dem_cm is None:
            return 0.0
        h, w = self.dem_cm.shape
        ci = int(round((x - self.dem_origin_xy[0]) / self.dem_resolution_m))
        ri = int(round((y - self.dem_origin_xy[1]) / self.dem_resolution_m))
        if ri <= 0 or ri >= h - 1 or ci <= 0 or ci >= w - 1:
            return 0.0
        dz_dx = (float(self.dem_cm[ri, ci + 1]) - float(self.dem_cm[ri, ci - 1])) / (200.0 * self.dem_resolution_m)
        dz_dy = (float(self.dem_cm[ri + 1, ci]) - float(self.dem_cm[ri - 1, ci])) / (200.0 * self.dem_resolution_m)
        return float(math.degrees(math.atan(math.hypot(dz_dx, dz_dy))))

    def record_hazard_overlay(self, rec: HazardZoneRecord) -> None:
        for existing in self.hazard_overlay:
            if (
                math.hypot(rec.xyz[0] - existing.xyz[0], rec.xyz[1] - existing.xyz[1]) <= existing.radius_m
                and rec.surface_type == existing.surface_type
            ):
                return
        self.hazard_overlay.append(rec)

    def save_overlay_jsonl(self, path: str | Path) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for hz in self.hazard_overlay:
                f.write(json.dumps({
                    "xyz_m": list(hz.xyz),
                    "radius_m": hz.radius_m,
                    "surface_type": hz.surface_type.value,
                    "confidence": hz.confidence,
                    "timestamp_s": hz.timestamp_s,
                    "reason": hz.reason,
                }) + "\n")
        return len(self.hazard_overlay)

    def load_overlay_jsonl(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        count = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            rec = HazardZoneRecord(
                xyz=tuple(d["xyz_m"]),
                radius_m=float(d["radius_m"]),
                surface_type=SurfaceType(d["surface_type"]),
                confidence=float(d["confidence"]),
                timestamp_s=float(d["timestamp_s"]),
                reason=d.get("reason", ""),
            )
            self.record_hazard_overlay(rec)
            count += 1
        return count
```

---

## Phase 5D — Repo Hygiene

1. **Quarantine broken INT8 ONNX:** If `models/v0.1-mobilenetv3-small/surface_guard_mobilenetv3_small_int8.onnx` exists, move it to `delete/surface_guard_mobilenetv3_small_int8.onnx` (soft-delete).
2. **Update `.gitignore`:** Ensure `models/`, `runs/`, `delete/`, `__pycache__/`, `*.pyc`, `*.pt`, `*.onnx`, `.venv/`, `token.json`, `*.token`, `.hf_token` are ignored (remove any broad `*token*` rule).
3. **Update `README.md`:** Document the Phase 5A split micro-heads (`heads/`, `arbiter/safety_arbiter.py`), Phase 5B `offline_map_prior.py`, and the ENU/FLU coordinate convention.
4. **Test Environment:** Install `pytest` inside `.venv` if not already installed.

---

## Phase 5 Verification Tests (`tests/test_phase5.py`)

Create `tests/test_phase5.py`:

```python
"""Verification suite for Phase 5A (4 split micro-heads + SafetyArbiter) & 5B (OfflineMapPrior)."""
import tempfile
from pathlib import Path

from arbiter.safety_arbiter import SafetyArbiter
from battery_rth_guard import BatteryRTHGuard, GuardConfig
from contracts import DescentStage, HazardZoneRecord, SurfaceType
from heads import (
    DirectionHead,
    LandingHead,
    ManeuverabilityHead,
    MovabilityHead,
)
from offline_map_prior import OfflineMapPrior
from surface_detector import SurfaceDetector
from water_physics import WaterPhysicsConfig, apply_safety_veto
import numpy as np


def _patch(rgb_val, depth_val, nir_val, shape=(36, 36)):
    return (
        np.full((*shape, 3), rgb_val, dtype=np.uint8),
        np.full(shape, depth_val, dtype=np.float32),
        np.full(shape, nir_val, dtype=np.float32),
    )


def test_split_heads_and_arbiter_clamping_and_priority():
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)
    veto = apply_safety_veto(rep, sharpness_var=50.0, cfg=WaterPhysicsConfig())
    gdec = guard.update(0.1, (0.0, 0.0, 2.0), rep)

    l_out = LandingHead().predict(rep, veto, battery_pct=85.0)
    d_out = DirectionHead(cruise_speed_mps=3.5).predict((0.0, 0.0, 2.0), (20.0, 0.0, 2.0))
    m_out = ManeuverabilityHead().predict(left_clear_m=5.0, center_clear_m=5.0, right_clear_m=5.0)
    env = MovabilityHead(base_max_hspeed_mps=4.0).predict(battery_pct=10.0, rf_interference_score=0.6)

    cmd = SafetyArbiter().arbitrate(gdec, l_out, d_out, m_out, env)
    assert cmd.source == "ARBITER_NOMINAL"
    assert abs(cmd.vx) <= env.max_hspeed_mps + 1e-4

    # High-urgency obstacle must override nominal direction
    m_urgent = ManeuverabilityHead().predict(left_clear_m=4.0, center_clear_m=0.8, right_clear_m=1.0, closing_speed_mps=3.0)
    cmd_avoid = SafetyArbiter().arbitrate(gdec, l_out, d_out, m_urgent, env)
    assert cmd_avoid.source == "ARBITER_MANEUVER"
    assert cmd_avoid.vy > 0.0  # Steer LEFT (+vy in FLU)


def test_offline_map_prior_query_and_hazard_overlay_roundtrip():
    mp = OfflineMapPrior.synthetic_corridor()

    # Inside pond_alpha (15, 5)
    q_water = mp.query(15.0, 5.0)
    assert q_water.map_water_prior is True
    assert q_water.offline_map_zone == "WATER"
    assert q_water.nearest_clearing_xyz is not None

    # Record dynamic mud hazard and verify JSONL roundtrip
    hz = HazardZoneRecord((8.0, 2.0, 0.0), 1.5, SurfaceType.MUD_SWAMP, 0.9, 12.5, "Fresh mud")
    mp.record_hazard_overlay(hz)
    assert mp.query(8.0, 2.0).offline_map_zone == "HAZARD_OVERLAY"

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mission_hazards_overlay.jsonl"
        assert mp.save_overlay_jsonl(p) == 1
        mp2 = OfflineMapPrior.synthetic_corridor()
        assert mp2.load_overlay_jsonl(p) == 1
        assert mp2.query(8.0, 2.0).offline_map_zone == "HAZARD_OVERLAY"
```

### Final Verification Commands

```bash
pytest -v
python demo_runner.py
python sim/closed_loop_sim.py
```