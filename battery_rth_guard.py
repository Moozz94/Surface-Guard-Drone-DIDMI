"""
Per-1% Battery Tracker, Path-Memory Return-to-Home (RTH), Active Camera Recalculation,
3-Stage Landing & 1% Solid-Branch Emergency Perch Guard.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, List, Optional, Tuple
import math

from contracts import (
    AlertLevel,
    DescentStage,
    GuardDecision,
    HazardZoneRecord,
    LandingAction,
    SpotRecord,
    SurfaceReport,
    SurfaceType,
    TelemetryHUDData,
    VelocityCmd,
)


@dataclass
class GuardConfig:
    total_flight_time_s: float = 600.0
    return_speed_mps: float = 1.6
    descent_speed_mps: float = 0.5
    safety_factor: float = 1.35
    reserve_buffer_s: float = 15.0
    warn_margin_s: float = 40.0

    # Key battery % checkpoints forcing active multi-frame RGB+Depth recalculation
    # When rescan_every_1pct=True, every integer 1% drop triggers a recalculation automatically.
    rescan_every_1pct: bool = True
    rescan_checkpoints_pct: Tuple[int, ...] = (50, 25, 15, 10, 5, 3, 2, 1)
    critical_pct: float = 3.0
    terminal_pct: float = 1.0
    hard_cutoff_pct: float = 0.5

    # Descent & path memory parameters
    waypoint_spacing_m: float = 1.5
    spot_arrival_radius_m: float = 0.40
    stage1_min_alt_m: float = 1.8
    stage2_min_alt_m: float = 0.8
    touchdown_alt_m: float = 0.25
    wave_off_climb_m: float = 0.9
    stage_confirm_frames: int = 3
    blacklist_radius_m: float = 1.2
    branch_contact_accel_mps2: float = 14.5


class BatteryRTHGuard:
    """Tracks every 1% battery drop, predicts landing/RTH energy, and enforces solid landings."""

    def __init__(self, home_xyz: Tuple[float, float, float], cfg: Optional[GuardConfig] = None) -> None:
        self.cfg = cfg or GuardConfig()
        self.home_xyz = home_xyz
        self.battery_pct: float = 100.0
        self._last_int_pct: int = 100
        self.elapsed_s: float = 0.0

        # Breadcrumb path memory for accurate RTH distance & backtrack
        self.path_memory: List[Tuple[float, float, float]] = [home_xyz]
        self._home_spot = SpotRecord(
            home_xyz, SurfaceType.SAFE_LAND, priority=3, solidity_score=1.0, timestamp_s=0.0
        )
        self.spots: Deque[SpotRecord] = deque(maxlen=12)
        self.blacklist_xy: List[Tuple[float, float]] = []
        self.hazard_zones: List[HazardZoneRecord] = []
        self._last_hazard_warning: Optional[HazardZoneRecord] = None
        self._rth_waypoints: List[Tuple[float, float, float]] = []

        # Flight / landing state
        self.rth_requested: bool = False
        self.stage: DescentStage = DescentStage.CRUISE
        self.active_target: Optional[SpotRecord] = None
        self._confirm_count: int = 0
        self._wave_off_z: float = 0.0
        self.disarmed: bool = False

    def set_battery_pct(self, pct: float) -> None:
        self.battery_pct = max(0.0, min(100.0, float(pct)))
        self._last_int_pct = int(math.floor(self.battery_pct))

    def set_home_xyz(self, xyz: Tuple[float, float, float]) -> None:
        """Update home / pilot / host position dynamically (SI meters)."""
        self.home_xyz = xyz
        self._home_spot = SpotRecord(
            xyz, SurfaceType.SAFE_LAND, priority=3, solidity_score=1.0, timestamp_s=self.elapsed_s
        )
        if self.path_memory:
            self.path_memory[0] = xyz

    def trigger_rth(self) -> None:
        """Operator or failsafe Return-to-Home trigger (initializes breadcrumb backtrack)."""
        self.rth_requested = True
        self.active_target = self._home_spot
        self._rth_waypoints = list(reversed(self.path_memory))

    def _record_hazard(
        self, xyz: Tuple[float, float, float], surface: SurfaceReport, force: bool = False
    ) -> Optional[HazardZoneRecord]:
        if not force and (surface.is_solid or surface.surface_type == SurfaceType.UNKNOWN):
            return None
        for hz in self.hazard_zones:
            if self._hdist(xyz, hz.xyz) <= self.cfg.blacklist_radius_m and hz.surface_type == surface.surface_type:
                return hz
        rec = HazardZoneRecord(
            xyz=(round(xyz[0], 3), round(xyz[1], 3), round(xyz[2], 3)),
            radius_m=self.cfg.blacklist_radius_m,
            surface_type=surface.surface_type,
            confidence=round(surface.confidence, 3),
            timestamp_s=round(self.elapsed_s, 3),
            reason=surface.reason,
        )
        self.hazard_zones.append(rec)
        return rec

    def export_hazard_zones_jsonl(self, path: str | Path) -> int:
        import json

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for hz in self.hazard_zones:
                f.write(json.dumps({
                    "xyz_m": list(hz.xyz),
                    "radius_m": hz.radius_m,
                    "surface_type": hz.surface_type.value,
                    "confidence": hz.confidence,
                    "timestamp_s": hz.timestamp_s,
                    "reason": hz.reason,
                }) + "\n")
        return len(self.hazard_zones)

    def update(
        self,
        dt: float,
        drone_xyz: Tuple[float, float, float],
        surface: SurfaceReport,
        imu_accel_norm: float = 9.81,
    ) -> GuardDecision:
        dt = float(dt) if math.isfinite(dt) and dt > 0.0 else 0.0
        self.elapsed_s += dt
        if self.cfg.total_flight_time_s > 0:
            self.battery_pct = max(0.0, self.battery_pct - (dt / self.cfg.total_flight_time_s) * 100.0)
        rem_s = (self.battery_pct / 100.0) * self.cfg.total_flight_time_s

        # 1. Per-1% Battery Drop Tracker + Breadcrumb Path Recording
        cur_int_pct = int(math.floor(self.battery_pct))
        dropped_1pct = cur_int_pct < self._last_int_pct
        hit_checkpoint = dropped_1pct and any(
            cur_int_pct <= cp < self._last_int_pct for cp in self.cfg.rescan_checkpoints_pct
        )
        if dropped_1pct:
            self._last_int_pct = cur_int_pct
            if self._hdist(drone_xyz, self.path_memory[-1]) >= self.cfg.waypoint_spacing_m:
                self.path_memory.append(drone_xyz)

        # Record solid spots and structured hazard warnings discovered beneath the drone
        self._record_spot(drone_xyz, surface)
        self._last_hazard_warning = self._record_hazard(drone_xyz, surface)

        # 2. Compute RTH & Nearest Viable Landing Spot Predictions
        rth_dist_m = self._path_back_distance_m(drone_xyz)
        rth_time_s = self._est_time_s(rth_dist_m, drone_xyz[2])
        rth_batt_pct = self._time_to_pct(rth_time_s)
        rth_margin_pct = self.battery_pct - rth_batt_pct

        rth_possible = rem_s > rth_time_s
        allow_perch = self.battery_pct <= self.cfg.critical_pct
        best_spot = self._best_spot(drone_xyz, allow_perch=allow_perch, max_time_s=rem_s)

        prediction_reliable = (
            surface.confidence >= 0.55
            and surface.dropout_ratio < 0.40
            and best_spot is not None
        )
        if best_spot is not None:
            spot_dist_m: Optional[float] = self._hdist(drone_xyz, best_spot.xyz)
            t_land_s: Optional[float] = self._est_time_s(spot_dist_m, drone_xyz[2])
            batt_land_pct: Optional[float] = self._time_to_pct(t_land_s)
        else:
            spot_dist_m, t_land_s, batt_land_pct = None, None, None

        # Trigger active RGB+Depth photo retake / recalculation on every 1% drop (or checkpoints)
        request_rescan = (
            (self.cfg.rescan_every_1pct and dropped_1pct)
            or hit_checkpoint
            or (dropped_1pct and not prediction_reliable)
        )
        pickup_required = (not rth_possible) and (not self.disarmed)
        pickup_target = best_spot.xyz if (pickup_required and best_spot is not None) else None

        # 3. Already disarmed
        if self.disarmed:
            hud = self._hud(
                rem_s, surface, AlertLevel.TERMINAL_PERCH, True, False,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
                f"DISARMED on {surface.surface_type.value} at ({drone_xyz[0]:.1f}, {drone_xyz[1]:.1f}, {drone_xyz[2]:.1f}m)",
                rth_possible=False, pilot_pickup_required=True, pickup_target_xyz=drone_xyz,
            )
            return GuardDecision(
                LandingAction.CUT_MOTORS_DISARM, True, drone_xyz, VelocityCmd(0, 0, 0, 0), False, hud, drone_xyz,
                hazard_warning=self._last_hazard_warning,
            )

        # 4. Determine Alert Tier (checks BOTH safe-landing time AND RTH-to-home/pilot reachability)
        alert = self._alert_tier(rem_s, t_land_s, rth_time_s, prediction_reliable)

        # 5. Active Wave-Off Climb (caught hazard or loose canopy mid-descent)
        if self.stage == DescentStage.WAVE_OFF_CLIMB:
            if drone_xyz[2] < self._wave_off_z and self.battery_pct > self.cfg.terminal_pct:
                msg = f"WAVE-OFF: Climbing clear of {surface.surface_type.value} ({surface.reason})"
                hud = self._hud(
                    rem_s, surface, alert, prediction_reliable, True,
                    spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct, msg,
                    rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
                )
                return GuardDecision(
                    LandingAction.WAVE_OFF_CLIMB, True, None, VelocityCmd(0, 0, 0.75, 0), True, hud,
                    hazard_warning=self._last_hazard_warning,
                )
            self.stage = DescentStage.CRUISE
            self.active_target = None

        # 6. Terminal <= 1% / 0.5% Perch Protocol
        if alert == AlertLevel.TERMINAL_PERCH:
            return self._handle_terminal(
                drone_xyz, surface, imu_accel_norm, rem_s, prediction_reliable,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
            )

        # 7. Nominal / Warning / Uncertain Prediction (mission continues, operator warned)
        if alert in (AlertLevel.NOMINAL, AlertLevel.LOW_BATTERY_WARN, AlertLevel.PREDICTION_UNCERTAIN):
            if alert == AlertLevel.PREDICTION_UNCERTAIN:
                msg = f"WARN: Cannot reliably predict landing space ({surface.reason}) — retaking RGB+Depth scan!"
            elif alert == AlertLevel.LOW_BATTERY_WARN:
                land_info = (
                    f"Safe land {spot_dist_m:.1f}m needs {batt_land_pct:.1f}% ({t_land_s:.0f}s)"
                    if t_land_s is not None and batt_land_pct is not None and spot_dist_m is not None
                    else "Safe land spot unavailable"
                )
                msg = (
                    f"LOW_BATTERY ({self.battery_pct:.1f}%): RTH needs {rth_batt_pct:.1f}% "
                    f"(margin {rth_margin_pct:+.1f}%) | {land_info}"
                )
            else:
                msg = f"CRUISE ({self.battery_pct:.1f}%): Over {surface.surface_type.value} | RTH margin {rth_margin_pct:+.1f}%"
            action = LandingAction.RESCAN_RECALCULATE if request_rescan else LandingAction.CONTINUE_MISSION
            hud = self._hud(
                rem_s, surface, alert, prediction_reliable, request_rescan,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct, msg,
                rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
            )
            return GuardDecision(
                action, False, best_spot.xyz if best_spot else None, None, request_rescan, hud,
                hazard_warning=self._last_hazard_warning,
            )

        # 8. RTH, Safe-Land Divert (incl. RTH unreachable -> pilot pickup), or Critical Solid-Branch Search
        return self._handle_divert_and_descent(
            alert, drone_xyz, surface, imu_accel_norm, rem_s, prediction_reliable, request_rescan,
            spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
            allow_perch=(alert == AlertLevel.CRITICAL_PERCH_SEARCH),
            rth_possible=rth_possible,
            pickup_required=pickup_required,
            pickup_target=pickup_target,
        )

    def _handle_divert_and_descent(
        self, alert, drone_xyz, surface, imu_accel, rem_s, pred_ok, rescan,
        spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
        allow_perch: bool, rth_possible: bool = True, pickup_required: bool = False,
        pickup_target: Optional[Tuple[float, float, float]] = None,
    ) -> GuardDecision:
        # Clear an unreachable home target when diverting for pilot pickup
        candidate = self._best_spot(drone_xyz, allow_perch=allow_perch, max_time_s=rem_s)
        if (
            self.active_target is None
            or self._is_blacklisted(self.active_target.xyz)
            or (
                pickup_required
                and self._hdist(self.active_target.xyz, self.home_xyz) < 0.2
                and candidate is not None
                and self._hdist(candidate.xyz, self.home_xyz) >= 0.2
            )
        ):
            if alert == AlertLevel.RTH_ACTIVE and not self._is_blacklisted(self._home_spot.xyz):
                self.active_target = self._home_spot
                self._rth_waypoints = list(reversed(self.path_memory))
            else:
                self.active_target = candidate

        here_ok = surface.safe_for_normal_land or (allow_perch and surface.safe_for_perch and surface.is_solid)
        if alert != AlertLevel.RTH_ACTIVE and here_ok and self.stage == DescentStage.CRUISE and not self._is_blacklisted(drone_xyz):
            self.active_target = SpotRecord(
                (drone_xyz[0], drone_xyz[1], 0.0),
                surface.surface_type,
                surface.perch_priority,
                surface.solidity_score,
                self.elapsed_s,
            )

        if self.active_target is None:
            msg = f"{alert.value}: Searching for solid land or solid wood branch (rejecting {surface.surface_type.value})"
            hud = self._hud(
                rem_s, surface, alert, pred_ok, True,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct, msg,
                rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
            )
            return GuardDecision(
                LandingAction.TRANSIT_TO_SPOT, True, None, VelocityCmd(0.8, 0.0, 0.0, 0.35), True, hud,
                hazard_warning=self._last_hazard_warning,
            )

        dist = self._hdist(drone_xyz, self.active_target.xyz)
        if pickup_required:
            pickup_target = self.active_target.xyz
        if dist > self.cfg.spot_arrival_radius_m and self.stage == DescentStage.CRUISE:
            steer_xyz = self.active_target.xyz
            if alert == AlertLevel.RTH_ACTIVE and self._rth_waypoints:
                pop_r = max(0.8, self.cfg.spot_arrival_radius_m)
                while self._rth_waypoints and self._hdist(drone_xyz, self._rth_waypoints[0]) <= pop_r:
                    self._rth_waypoints.pop(0)
                if self._rth_waypoints:
                    steer_xyz = self._rth_waypoints[0]
            dx, dy = steer_xyz[0] - drone_xyz[0], steer_xyz[1] - drone_xyz[1]
            sdist = math.hypot(dx, dy)
            spd = min(self.cfg.return_speed_mps, max(0.5, dist))
            cmd = (
                VelocityCmd((dx / sdist) * spd, (dy / sdist) * spd, 0.0, 0.0)
                if sdist > 1e-6
                else VelocityCmd(0.0, 0.0, 0.0, 0.0)
            )
            if pickup_required:
                need_pct = self._time_to_pct(self._est_time_s(dist, drone_xyz[2]))
                msg = (
                    f"NO RTH (need {rth_batt_pct:.1f}%, have {self.battery_pct:.1f}%): "
                    f"PILOT PICKUP REQUIRED -> {self.active_target.surface_type.value} "
                    f"({self.active_target.xyz[0]:.1f}, {self.active_target.xyz[1]:.1f}) "
                    f"[{dist:.1f}m | {need_pct:.1f}% batt]"
                )
            else:
                msg = f"{alert.value}: Transit {dist:.1f}m to {self.active_target.surface_type.value}"
            hud = self._hud(
                rem_s, surface, alert, pred_ok, rescan,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct, msg,
                rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
            )
            return GuardDecision(
                LandingAction.TRANSIT_TO_SPOT, True, self.active_target.xyz, cmd, rescan, hud,
                pickup_xyz=pickup_target, hazard_warning=self._last_hazard_warning,
            )

        # Multi-Stage Descent (Stage 1 -> Stage 2 -> Stage 3 Solidity/Propwash Check)
        z = drone_xyz[2]
        spot_ok = surface.is_solid and (surface.safe_for_normal_land or (allow_perch and surface.safe_for_perch))
        if not spot_ok:
            return self._wave_off(
                alert, drone_xyz, surface, rem_s,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
            )

        if z > self.cfg.stage1_min_alt_m:
            self.stage = DescentStage.STAGE_1_SCREEN
            self._confirm_count = 0
            hud = self._hud(
                rem_s, surface, alert, True, False,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
                f"STAGE 1 OK ({surface.surface_type.value}): Descending",
                rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
            )
            return GuardDecision(
                LandingAction.DESCEND_STAGE_1, True, self.active_target.xyz,
                VelocityCmd(0, 0, -self.cfg.descent_speed_mps, 0), False, hud,
                pickup_xyz=pickup_target, hazard_warning=self._last_hazard_warning,
            )

        if z > self.cfg.stage2_min_alt_m:
            self.stage = DescentStage.STAGE_2_VERIFY
            self._confirm_count += 1
            vz = 0.0 if self._confirm_count < self.cfg.stage_confirm_frames else -0.35
            off_x, off_y = surface.target_offset_xy
            hud = self._hud(
                rem_s, surface, alert, True, True,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
                f"STAGE 2 VERIFY ({self._confirm_count}/{self.cfg.stage_confirm_frames}): {surface.surface_type.value}",
                rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
            )
            return GuardDecision(
                LandingAction.HOVER_STAGE_2_SCAN, True, self.active_target.xyz,
                VelocityCmd(off_x * 0.25, off_y * 0.25, vz, 0), True, hud,
                pickup_xyz=pickup_target, hazard_warning=self._last_hazard_warning,
            )

        # Stage 3: Pre-touchdown solidity & propwash verification
        self.stage = DescentStage.STAGE_3_SOLIDITY
        if z <= self.cfg.touchdown_alt_m or (
            surface.surface_type == SurfaceType.SOLID_BRANCH and imu_accel >= self.cfg.branch_contact_accel_mps2
        ):
            return self._disarm(
                alert, drone_xyz, surface, rem_s,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
            )

        off_x, off_y = surface.target_offset_xy
        hud = self._hud(
            rem_s, surface, alert, True, False,
            spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
            f"STAGE 3 SOLIDITY OK ({surface.surface_type.value}): Final descent",
            rth_possible=rth_possible, pilot_pickup_required=pickup_required, pickup_target_xyz=pickup_target,
        )
        return GuardDecision(
            LandingAction.DESCEND_STAGE_3_SOLIDITY, True, self.active_target.xyz,
            VelocityCmd(off_x * 0.2, off_y * 0.2, -0.22, 0), False, hud,
            pickup_xyz=pickup_target, hazard_warning=self._last_hazard_warning,
        )

    def _handle_terminal(
        self, drone_xyz, surface, imu_accel, rem_s, pred_ok,
        spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
    ) -> GuardDecision:
        if (
            self.battery_pct <= self.cfg.hard_cutoff_pct
            or drone_xyz[2] <= self.cfg.touchdown_alt_m
            or imu_accel >= self.cfg.branch_contact_accel_mps2
        ):
            return self._disarm(
                AlertLevel.TERMINAL_PERCH, drone_xyz, surface, rem_s,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct,
            )

        if surface.is_solid and (surface.safe_for_normal_land or surface.safe_for_perch):
            off_x, off_y = surface.target_offset_xy
            msg = f"TERMINAL ({self.battery_pct:.2f}%): Centering & perching on solid {surface.surface_type.value}"
            hud = self._hud(
                rem_s, surface, AlertLevel.TERMINAL_PERCH, True, False,
                spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct, msg,
            )
            return GuardDecision(
                LandingAction.EMERGENCY_PERCH_DESCENT, True, drone_xyz,
                VelocityCmd(off_x * 0.35, off_y * 0.35, -0.28, 0), False, hud,
                hazard_warning=self._last_hazard_warning,
            )

        escape = self._best_spot(drone_xyz, allow_perch=True)
        if escape is not None:
            dx, dy = escape.xyz[0] - drone_xyz[0], escape.xyz[1] - drone_xyz[1]
            d = max(1e-6, math.hypot(dx, dy))
            cmd = VelocityCmd((dx / d) * self.cfg.return_speed_mps, (dy / d) * self.cfg.return_speed_mps, -0.08, 0)
        else:
            cmd = VelocityCmd(1.2, 0.0, -0.08, 0)
        msg = f"TERMINAL ESCAPE ({self.battery_pct:.2f}%): Avoiding {surface.surface_type.value} -> seeking solid branch/land"
        hud = self._hud(
            rem_s, surface, AlertLevel.TERMINAL_PERCH, pred_ok, True,
            spot_dist_m, t_land_s, batt_land_pct, rth_dist_m, rth_time_s, rth_batt_pct, rth_margin_pct, msg,
        )
        return GuardDecision(
            LandingAction.EMERGENCY_PERCH_DESCENT, True, escape.xyz if escape else None, cmd, True, hud,
            hazard_warning=self._last_hazard_warning,
        )

    def _wave_off(self, alert, drone_xyz, surface, rem_s, spot_d, t_l, b_l, rth_d, rth_t, rth_b, rth_m) -> GuardDecision:
        self.blacklist_xy.append((drone_xyz[0], drone_xyz[1]))
        self._last_hazard_warning = self._record_hazard(drone_xyz, surface, force=True)
        self.active_target = None
        self._rth_waypoints = []
        self._confirm_count = 0
        self.stage = DescentStage.WAVE_OFF_CLIMB
        self._wave_off_z = drone_xyz[2] + self.cfg.wave_off_climb_m
        msg = f"ABORT DESCENT: {surface.surface_type.value} ({surface.reason}) -> Blacklisted & climbing"
        hud = self._hud(rem_s, surface, alert, False, True, spot_d, t_l, b_l, rth_d, rth_t, rth_b, rth_m, msg)
        return GuardDecision(
            LandingAction.WAVE_OFF_CLIMB, True, None, VelocityCmd(0, 0, 0.75, 0), True, hud,
            hazard_warning=self._last_hazard_warning,
        )

    def _disarm(self, alert, drone_xyz, surface, rem_s, spot_d, t_l, b_l, rth_d, rth_t, rth_b, rth_m) -> GuardDecision:
        self.disarmed = True
        self._confirm_count = 0
        self.stage = DescentStage.FINAL_TOUCHDOWN
        msg = f"TOUCHDOWN & DISARM on {surface.surface_type.value} | Pickup=({drone_xyz[0]:.2f}, {drone_xyz[1]:.2f}, {drone_xyz[2]:.2f}m)"
        hud = self._hud(
            rem_s, surface, alert, True, False, spot_d, t_l, b_l, rth_d, rth_t, rth_b, rth_m, msg,
            pilot_pickup_required=True, pickup_target_xyz=drone_xyz,
        )
        return GuardDecision(
            LandingAction.CUT_MOTORS_DISARM, True, drone_xyz, VelocityCmd(0, 0, 0, 0), False, hud,
            pickup_xyz=drone_xyz, hazard_warning=self._last_hazard_warning,
        )

    def _record_spot(self, xyz: Tuple[float, float, float], surface: SurfaceReport) -> None:
        if not surface.is_solid or surface.perch_priority == 0 or self._is_blacklisted(xyz):
            return
        if any(self._hdist(xyz, s.xyz) < 1.5 and s.priority >= surface.perch_priority for s in self.spots):
            return
        self.spots.append(
            SpotRecord(xyz, surface.surface_type, surface.perch_priority, surface.solidity_score, self.elapsed_s)
        )

    def _best_spot(
        self, xyz: Tuple[float, float, float], allow_perch: bool, max_time_s: Optional[float] = None
    ) -> Optional[SpotRecord]:
        candidates = [self._home_spot, *self.spots]
        valid = [s for s in candidates if not self._is_blacklisted(s.xyz) and (allow_perch or s.priority == 3)]
        if not valid:
            return None
        if max_time_s is not None:
            reachable = [s for s in valid if self._est_time_s(self._hdist(xyz, s.xyz), xyz[2]) <= max_time_s]
            if reachable:
                valid = reachable
        return min(valid, key=lambda s: self._hdist(xyz, s.xyz) - (3.5 * s.priority) - (1.5 * s.solidity_score))

    def _alert_tier(
        self, rem_s: float, t_land_s: Optional[float], rth_time_s: float, pred_ok: bool
    ) -> AlertLevel:
        if self.battery_pct <= self.cfg.terminal_pct:
            return AlertLevel.TERMINAL_PERCH
        if self.battery_pct <= self.cfg.critical_pct:
            return AlertLevel.CRITICAL_PERCH_SEARCH
        # Point of no return: cannot make it back to home/pilot -> abort RTH and land safely for pickup
        if rem_s <= rth_time_s:
            return AlertLevel.SAFE_LAND_DIVERT
        if self.rth_requested:
            return AlertLevel.RTH_ACTIVE
        if t_land_s is not None and rem_s <= t_land_s:
            return AlertLevel.SAFE_LAND_DIVERT
        if (t_land_s is not None and rem_s <= t_land_s + self.cfg.warn_margin_s) or (
            rem_s <= rth_time_s + self.cfg.warn_margin_s
        ):
            return AlertLevel.LOW_BATTERY_WARN
        if not pred_ok:
            return AlertLevel.PREDICTION_UNCERTAIN
        return AlertLevel.NOMINAL

    def _path_back_distance_m(self, drone_xyz: Tuple[float, float, float]) -> float:
        pts = self.path_memory + [drone_xyz]
        return sum(self._hdist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))

    def _est_time_s(self, dist_m: float, alt_m: float) -> float:
        t_move = dist_m / max(0.2, self.cfg.return_speed_mps)
        t_desc = max(0.0, alt_m) / max(0.1, self.cfg.descent_speed_mps)
        return self.cfg.safety_factor * (t_move + t_desc) + self.cfg.reserve_buffer_s

    def _time_to_pct(self, seconds: float) -> float:
        return (seconds / max(1e-6, self.cfg.total_flight_time_s)) * 100.0

    def _is_blacklisted(self, xyz: Tuple[float, float, float]) -> bool:
        return any(math.hypot(xyz[0] - bx, xyz[1] - by) <= self.cfg.blacklist_radius_m for bx, by in self.blacklist_xy)

    @staticmethod
    def _hdist(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    def _hud(
        self, rem_s, surface, alert, pred_ok, rescan, spot_d, t_l, b_l, rth_d, rth_t, rth_b, rth_m, msg,
        rth_possible: Optional[bool] = None, pilot_pickup_required: Optional[bool] = None,
        pickup_target_xyz: Optional[Tuple[float, float, float]] = None,
    ) -> TelemetryHUDData:
        if rth_possible is None:
            rth_possible = rem_s > rth_t
        if pilot_pickup_required is None:
            pilot_pickup_required = not rth_possible
        return TelemetryHUDData(
            battery_pct=self.battery_pct, remaining_flight_s=rem_s,
            surface_type=surface.surface_type, is_solid=surface.is_solid,
            stage=self.stage, alert_level=alert, prediction_reliable=pred_ok,
            rescan_triggered=rescan, nearest_spot_dist_m=spot_d,
            time_to_land_s=t_l, battery_needed_land_pct=b_l,
            rth_dist_m=rth_d, rth_time_s=rth_t,
            rth_battery_needed_pct=rth_b, rth_battery_margin_pct=rth_m,
            status_message=msg, rth_possible=rth_possible,
            pilot_pickup_required=pilot_pickup_required,
            pickup_target_xyz=pickup_target_xyz,
        )
