# DIDMI Surface Guard — Head-Unit Manual No-Fly Zone (NFZ) & No-Land Zone (NLZ) Patch

> **Target Runner:** Antigravity
> **Repo Root:** `g:\office\Moozz\DIDMI surface gaurd landing`
> **Prerequisite:** Phases 1–5 complete (21/21 `pytest` passing).
> **Note:** Uses `veto.verdict` (matching `water_physics.py`) and preserves all existing ENU/FLU contracts and tests.

---

## 0. Verification Summary of Current Results
- **21/21 `pytest` tests passing** (`tests/test_module.py` + `tests/test_phase5.py`).
- **3/3 closed-loop scenarios passing** (`water_ripple_rth_divert`, `wave_off_hazard_blacklist`, `terminal_1pct_branch_perch`).
- **Real telemetry confirmed:** `sim_world_state_packets.jsonl` now logs real `depth_std_m`, `slope_deg`, and `nir_mean`, and `hud_preview.png` renders cleanly.
- **This Patch Adds:**
  1. Manual **No-Fly Zone (`NO_FLY_ZONE`)** — strictly forbids both flight and landing; `SafetyArbiter` enforces immediate Priority-0 keep-out repulsion (`ARBITER_NFZ_KEEP_OUT`).
  2. Manual **No-Land Zone (`NO_LAND_ZONE`)** — allows normal fly-over, but strictly blocks `LandingHead` from approving landing/perching and prevents `SafetyArbiter` from descending (`vz < 0`).
  3. **Head-Unit Zone Manager (`head_unit_zones.py`)** — simple CLI & Python API for the Head Unit operator to manually add, remove, list, and export `head_manual_zones.jsonl` to push to drones.

---

## 1. Update `offline_map_prior.py`
Replace `offline_map_prior.py` with the updated version below (100% backwards-compatible with existing `MapZone`, `MapPriorResult`, and `OfflineMapPrior` callers):

```python
"""
Offline Open Map Prior Engine + Head-Unit Manual No-Fly / No-Land Zones.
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
    kind: str  # "WATER" | "CLEARING" | "OBSTACLE" | "NO_FLY_ZONE" | "NO_LAND_ZONE"
    center_xy: Tuple[float, float]
    radius_m: float
    min_alt_m: float = 0.0
    max_alt_m: float = 999.0
    manual: bool = False
    reason: str = ""


@dataclass(frozen=True)
class MapPriorResult:
    map_water_prior: bool
    nearest_water_dist_m: float
    nearest_clearing_xyz: Optional[Tuple[float, float, float]]
    terrain_slope_prior_deg: float
    offline_map_zone: str  # "NO_FLY_ZONE" | "NO_LAND_ZONE" | "WATER" | "CLEARING" | "OPEN_CORRIDOR" | "HAZARD_OVERLAY"
    in_no_fly_zone: bool = False
    in_no_land_zone: bool = False
    nfz_repulsion_xy: Tuple[float, float] = (0.0, 0.0)


class OfflineMapPrior:
    """Two-way offline corridor map prior + Head-Unit manual NFZ/NLZ + in-flight hazard overlay."""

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
        dem_cm = np.zeros((50, 50), dtype=np.int16)
        for r in range(30, 50):
            dem_cm[r, 30:50] = int((r - 30) * 18)  # ~10 deg slope
        return cls(zones=zones, dem_cm=dem_cm, dem_origin_xy=(-5.0, -25.0), dem_resolution_m=1.0)

    # --- Head-Unit Manual Zone Controls ---
    def add_no_fly_zone(
        self,
        name: str,
        center_xy: Tuple[float, float],
        radius_m: float,
        min_alt_m: float = 0.0,
        max_alt_m: float = 999.0,
        reason: str = "Head-unit manual NFZ",
    ) -> MapZone:
        self.remove_manual_zone(name)
        z = MapZone(
            name=name,
            kind="NO_FLY_ZONE",
            center_xy=(float(center_xy[0]), float(center_xy[1])),
            radius_m=float(radius_m),
            min_alt_m=float(min_alt_m),
            max_alt_m=float(max_alt_m),
            manual=True,
            reason=reason,
        )
        self.zones.append(z)
        return z

    def add_no_land_zone(
        self,
        name: str,
        center_xy: Tuple[float, float],
        radius_m: float,
        reason: str = "Head-unit manual NLZ",
    ) -> MapZone:
        self.remove_manual_zone(name)
        z = MapZone(
            name=name,
            kind="NO_LAND_ZONE",
            center_xy=(float(center_xy[0]), float(center_xy[1])),
            radius_m=float(radius_m),
            manual=True,
            reason=reason,
        )
        self.zones.append(z)
        return z

    def remove_manual_zone(self, name: str) -> bool:
        before = len(self.zones)
        self.zones = [z for z in self.zones if not (z.manual and z.name == name)]
        return len(self.zones) < before

    def list_manual_zones(self) -> List[MapZone]:
        return [z for z in self.zones if z.manual]

    def save_manual_zones_jsonl(self, path: str | Path) -> int:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        manual_zones = self.list_manual_zones()
        with open(out, "w", encoding="utf-8") as f:
            for z in manual_zones:
                f.write(json.dumps({
                    "name": z.name,
                    "kind": z.kind,
                    "center_xy": list(z.center_xy),
                    "radius_m": z.radius_m,
                    "min_alt_m": z.min_alt_m,
                    "max_alt_m": z.max_alt_m,
                    "reason": z.reason,
                }) + "\n")
        return len(manual_zones)

    def load_manual_zones_jsonl(self, path: str | Path) -> int:
        p = Path(path)
        if not p.exists():
            return 0
        count = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if d["kind"] == "NO_FLY_ZONE":
                self.add_no_fly_zone(
                    d["name"], tuple(d["center_xy"]), float(d["radius_m"]),
                    float(d.get("min_alt_m", 0.0)), float(d.get("max_alt_m", 999.0)),
                    d.get("reason", ""),
                )
            elif d["kind"] == "NO_LAND_ZONE":
                self.add_no_land_zone(
                    d["name"], tuple(d["center_xy"]), float(d["radius_m"]),
                    d.get("reason", ""),
                )
            count += 1
        return count

    # --- Spatial Query ---
    def _is_restricted_xy(self, x: float, y: float) -> bool:
        for zn in self.zones:
            if zn.kind in ("NO_FLY_ZONE", "NO_LAND_ZONE"):
                if math.hypot(x - zn.center_xy[0], y - zn.center_xy[1]) <= zn.radius_m:
                    return True
        return False

    def query(self, x: float, y: float, z: float = 0.0) -> MapPriorResult:
        water_prior = False
        in_nfz = False
        in_nlz = False
        repulse_x, repulse_y = 0.0, 0.0
        min_water_dist = 999.0
        zone_label = "OPEN_CORRIDOR"

        for zn in self.zones:
            dx = x - zn.center_xy[0]
            dy = y - zn.center_xy[1]
            dist_center = math.hypot(dx, dy)
            d_edge = dist_center - zn.radius_m

            if zn.kind == "NO_FLY_ZONE" and d_edge <= 0.0 and zn.min_alt_m <= z <= zn.max_alt_m:
                in_nfz = True
                zone_label = "NO_FLY_ZONE"
                if dist_center > 1e-6:
                    repulse_x += dx / dist_center
                    repulse_y += dy / dist_center
                else:
                    repulse_x += 1.0  # Default East escape if dead-center
            elif zn.kind == "NO_LAND_ZONE" and d_edge <= 0.0:
                in_nlz = True
                if not in_nfz:
                    zone_label = "NO_LAND_ZONE"
            elif zn.kind == "WATER":
                min_water_dist = min(min_water_dist, max(0.0, d_edge))
                if d_edge <= 0.0:
                    water_prior = True
                    if not in_nfz and not in_nlz:
                        zone_label = "WATER"
            elif zn.kind == "CLEARING" and d_edge <= 0.0 and zone_label == "OPEN_CORRIDOR":
                zone_label = "CLEARING"

        r_norm = math.hypot(repulse_x, repulse_y)
        if r_norm > 1e-6:
            repulse_x /= r_norm
            repulse_y /= r_norm

        for hz in self.hazard_overlay:
            if math.hypot(x - hz.xyz[0], y - hz.xyz[1]) <= hz.radius_m:
                if hz.surface_type == SurfaceType.WATER:
                    water_prior = True
                    min_water_dist = 0.0
                if not in_nfz and not in_nlz:
                    zone_label = "HAZARD_OVERLAY"

        # Nearest clearing (excluding clearings inside manual NFZ/NLZ)
        clearings = [
            zn for zn in self.zones
            if zn.kind == "CLEARING" and not self._is_restricted_xy(zn.center_xy[0], zn.center_xy[1])
        ]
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
            in_no_fly_zone=in_nfz,
            in_no_land_zone=in_nlz,
            nfz_repulsion_xy=(round(repulse_x, 4), round(repulse_y, 4)),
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

## 2. Update `heads/landing_head.py`
Update `heads/landing_head.py` to enforce `in_no_fly_zone` and `in_no_land_zone` at Priority 0 (keeping `veto.verdict` intact):

```python
"""Landing / Surface Guard micro-head wrapping SurfaceReport + VetoDecision + Head-Unit NFZ/NLZ."""
from __future__ import annotations

from typing import Optional

from contracts import HazardZoneRecord, SurfaceReport, SurfaceType
from heads.contracts_heads import LandingHeadOutput
from water_physics import VetoDecision


class LandingHead:
    """Specialized Surface Guard decision head (always subordinate to NFZ/NLZ & hard physics vetoes)."""

    def predict(
        self,
        report: SurfaceReport,
        veto: VetoDecision,
        battery_pct: float,
        hazard_warning: Optional[HazardZoneRecord] = None,
        in_no_land_zone: bool = False,
        in_no_fly_zone: bool = False,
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
```

---

## 3. Update `arbiter/safety_arbiter.py`
Update `arbiter/safety_arbiter.py` to accept optional `map_prior: Optional[MapPriorResult] = None`, enforce Priority-0 `ARBITER_NFZ_KEEP_OUT`, and block descent (`vz < 0`) inside `NO_LAND_ZONE`:

```python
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
```

---

## 4. Create Head-Unit Manual Zone CLI (`head_unit_zones.py`)
Create `head_unit_zones.py` in the repo root so the Head Unit operator can manually add/remove/list NFZ & NLZ zones and persist them to `runs/head_manual_zones.jsonl`:

```python
"""
Head-Unit Manual No-Fly Zone (NFZ) & No-Land Zone (NLZ) Manager CLI.
Usage examples:
  python head_unit_zones.py add-nfz --name tower_1 --x 20 --y 0 --radius 3.0 --reason "Radio tower"
  python head_unit_zones.py add-nlz --name roof_pad --x 5 --y 0 --radius 2.5 --reason "Private helipad"
  python head_unit_zones.py list
  python head_unit_zones.py remove --name tower_1
"""
from __future__ import annotations

import argparse
from pathlib import Path

from offline_map_prior import OfflineMapPrior

DEFAULT_ZONES_FILE = Path("runs/head_manual_zones.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser(description="DIDMI Head-Unit Manual NFZ/NLZ Manager")
    parser.add_argument("--file", type=Path, default=DEFAULT_ZONES_FILE, help="Path to manual zones JSONL")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_nfz = sub.add_parser("add-nfz", help="Add or update a manual NO_FLY_ZONE")
    p_nfz.add_argument("--name", required=True)
    p_nfz.add_argument("--x", type=float, required=True)
    p_nfz.add_argument("--y", type=float, required=True)
    p_nfz.add_argument("--radius", type=float, required=True)
    p_nfz.add_argument("--min-alt", type=float, default=0.0)
    p_nfz.add_argument("--max-alt", type=float, default=999.0)
    p_nfz.add_argument("--reason", default="Head-unit manual NFZ")

    p_nlz = sub.add_parser("add-nlz", help="Add or update a manual NO_LAND_ZONE")
    p_nlz.add_argument("--name", required=True)
    p_nlz.add_argument("--x", type=float, required=True)
    p_nlz.add_argument("--y", type=float, required=True)
    p_nlz.add_argument("--radius", type=float, required=True)
    p_nlz.add_argument("--reason", default="Head-unit manual NLZ")

    p_rm = sub.add_parser("remove", help="Remove a manual zone by name")
    p_rm.add_argument("--name", required=True)

    sub.add_parser("list", help="List all manual NFZ/NLZ zones")

    args = parser.parse_args()
    mp = OfflineMapPrior()
    mp.load_manual_zones_jsonl(args.file)

    if args.cmd == "add-nfz":
        z = mp.add_no_fly_zone(args.name, (args.x, args.y), args.radius, args.min_alt, args.max_alt, args.reason)
        mp.save_manual_zones_jsonl(args.file)
        print(f"ADDED {z.kind}: {z.name} @ {z.center_xy} r={z.radius_m}m alt=[{z.min_alt_m},{z.max_alt_m}]m -> {args.file}")
    elif args.cmd == "add-nlz":
        z = mp.add_no_land_zone(args.name, (args.x, args.y), args.radius, args.reason)
        mp.save_manual_zones_jsonl(args.file)
        print(f"ADDED {z.kind}: {z.name} @ {z.center_xy} r={z.radius_m}m -> {args.file}")
    elif args.cmd == "remove":
        removed = mp.remove_manual_zone(args.name)
        mp.save_manual_zones_jsonl(args.file)
        print(f"REMOVED '{args.name}': {removed} -> {args.file}")
    elif args.cmd == "list":
        zones = mp.list_manual_zones()
        if not zones:
            print(f"No manual zones in {args.file}")
        for z in zones:
            print(f"- [{z.kind}] {z.name}: center={z.center_xy}, r={z.radius_m}m, alt=[{z.min_alt_m},{z.max_alt_m}]m ({z.reason})")


if __name__ == "__main__":
    main()
```

---

## 5. Append Regression Test to `tests/test_phase5.py`
Append this test to `tests/test_phase5.py`:

```python
def test_head_unit_manual_nfz_and_nlz_enforcement():
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)
    veto = apply_safety_veto(rep, sharpness_var=50.0, cfg=WaterPhysicsConfig())
    gdec = guard.update(0.1, (5.0, 0.0, 2.0), rep)

    mp = OfflineMapPrior.synthetic_corridor()
    mp.add_no_land_zone("heli_pad_private", center_xy=(5.0, 0.0), radius_m=2.5, reason="Operator manual NLZ")
    mp.add_no_fly_zone("tower_restricted", center_xy=(20.0, 0.0), radius_m=3.0, reason="Operator manual NFZ")

    # 1. Inside NO_LAND_ZONE: fly-over allowed, landing strictly rejected
    q_nlz = mp.query(5.0, 0.0, z=2.0)
    assert q_nlz.in_no_land_zone is True and q_nlz.in_no_fly_zone is False
    l_nlz = LandingHead().predict(rep, veto, battery_pct=80.0, in_no_land_zone=q_nlz.in_no_land_zone)
    assert l_nlz.decision == "REJECT_HAZARD"

    d_out = DirectionHead().predict((5.0, 0.0, 2.0), (12.0, 0.0, 2.0))
    m_clear = ManeuverabilityHead().predict(5.0, 5.0, 5.0)
    env = MovabilityHead().predict(battery_pct=80.0)
    cmd_nlz = SafetyArbiter().arbitrate(gdec, l_nlz, d_out, m_clear, env, map_prior=q_nlz)
    assert cmd_nlz.source == "ARBITER_NOMINAL"
    assert cmd_nlz.vz >= 0.0  # Descent blocked

    # 2. Inside NO_FLY_ZONE: immediate keep-out repulsion + landing rejected
    q_nfz = mp.query(21.0, 0.0, z=2.0)
    assert q_nfz.in_no_fly_zone is True
    assert q_nfz.nfz_repulsion_xy[0] > 0.9  # Pushed East away from center (20, 0)
    l_nfz = LandingHead().predict(rep, veto, battery_pct=80.0, in_no_fly_zone=q_nfz.in_no_fly_zone)
    assert l_nfz.decision == "REJECT_HAZARD"
    cmd_nfz = SafetyArbiter().arbitrate(gdec, l_nfz, d_out, m_clear, env, map_prior=q_nfz)
    assert cmd_nfz.source == "ARBITER_NFZ_KEEP_OUT"
    assert cmd_nfz.vx > 0.0 and cmd_nfz.vz >= 0.0

    # 3. Head-Unit JSONL save/load roundtrip
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "head_manual_zones.jsonl"
        assert mp.save_manual_zones_jsonl(p) == 2
        mp2 = OfflineMapPrior.synthetic_corridor()
        assert mp2.load_manual_zones_jsonl(p) == 2
        assert mp2.query(21.0, 0.0, z=2.0).in_no_fly_zone is True
        assert mp2.query(5.0, 0.0, z=2.0).in_no_land_zone is True
```

---

## 6. Verification Commands
Run in `.venv`:
```bash
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe head_unit_zones.py add-nfz --name tower_1 --x 20 --y 0 --radius 3.0 --reason "Radio tower"
.venv\Scripts\python.exe head_unit_zones.py add-nlz --name roof_pad --x 5 --y 0 --radius 2.5 --reason "Private helipad"
.venv\Scripts\python.exe head_unit_zones.py list
```