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
