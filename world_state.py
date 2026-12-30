"""
Compact WorldState packet & EventGate data-elimination filter for DIDMI.
Zero external dependencies (stdlib only).

One ~300-byte compiled packet serves multiple purposes:
  - Surface Guard / RTH / Pilot-pickup telemetry (tiny radio/MAVLink/LoRa payload)
  - Swarm hazard sharing (no video streaming needed)
  - Active-learning raw-frame trigger (save RGB+Depth ONLY on novel/ambiguous frames)
  - Event-driven Layer 3 thinking LLM input (wake LLM ONLY when needs_reasoning=True)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from typing import Optional, Tuple

from contracts import AlertLevel, GuardDecision, LandingAction, SurfaceReport, SurfaceType
from water_physics import IGEAdvisory, VetoDecision

_HAZARD_SURFACES = frozenset(
    {
        SurfaceType.WATER,
        SurfaceType.GLASS_GLARE,
        SurfaceType.MUD_SWAMP,
        SurfaceType.SINKHOLE,
        SurfaceType.LOOSE_CANOPY,
        SurfaceType.UNKNOWN,
    }
)


@dataclass(frozen=True)
class WorldState:
    schema_version: str
    flight_id: str
    t_mono_s: float
    frame_convention: str
    xyz_m: Tuple[float, float, float]
    battery_pct: float
    remaining_flight_s: float
    rth_dist_m: float
    rth_battery_needed_pct: float
    rth_margin_pct: float
    rth_possible: bool
    pilot_pickup_required: bool
    pickup_target_xyz: Optional[Tuple[float, float, float]]
    surface_type: str
    is_solid: bool
    confidence: float
    dropout_ratio: float
    porosity_ratio: float
    sharpness_var: float
    water_depth_est_m: Optional[float]
    water_depth_regime: str
    veto_source: str
    vetoed: bool
    ige_spray_risk: bool
    action: str
    alert_level: str
    save_raw_frame: bool
    needs_reasoning: bool
    trigger_reasons: Tuple[str, ...]
    depth_std_m: float = 0.0
    slope_deg: float = 0.0
    nir_mean: float = 0.5

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))


class EventGate:
    """
    Filters redundant cruise frames before logging, radio transmission, or LLM reasoning.
    """

    def __init__(
        self,
        heartbeat_s: float = 5.0,
        low_conf_thresh: float = 0.65,
        reasoning_cooldown_s: float = 5.0,
    ) -> None:
        self.heartbeat_s = max(0.5, float(heartbeat_s))
        self.low_conf_thresh = float(low_conf_thresh)
        self.reasoning_cooldown_s = max(1.0, float(reasoning_cooldown_s))
        self._prev_key: Optional[Tuple[str, str, str, bool]] = None
        self._prev_reasoning_sig: Tuple[str, ...] = ()
        self._last_int_pct: Optional[int] = None
        self._last_emit_s: float = -1e9
        self._last_reasoning_s: float = -1e9
        self.total_frames: int = 0
        self.emitted_frames: int = 0
        self.raw_saves: int = 0
        self.reasoning_triggers: int = 0

    def evaluate(
        self,
        flight_id: str,
        t_mono_s: float,
        xyz_m: Tuple[float, float, float],
        decision: GuardDecision,
        veto: Optional[VetoDecision] = None,
        ige: Optional[IGEAdvisory] = None,
        report: Optional[SurfaceReport] = None,
        frame_convention: str = "TBD",
    ) -> Optional[WorldState]:
        self.total_frames += 1
        hud = decision.hud
        cur_int_pct = int(math.floor(hud.battery_pct))
        cur_key = (hud.surface_type.value, decision.action.value, hud.alert_level.value, hud.rth_possible)

        emit_reasons = []
        reason_triggers = []
        save_raw = False

        if self._prev_key is None or cur_key != self._prev_key:
            emit_reasons.append("STATE_CHANGE")
        if self._last_int_pct is not None and cur_int_pct < self._last_int_pct:
            emit_reasons.append("BATT_1PCT_DROP")
        if t_mono_s - self._last_emit_s >= self.heartbeat_s:
            emit_reasons.append("HEARTBEAT")

        vetoed = bool(veto.vetoed) if veto is not None else False
        veto_src = veto.veto_source if veto is not None else "NONE"
        conf = report.confidence if report is not None else (1.0 if hud.prediction_reliable else 0.0)

        if vetoed:
            save_raw = True
            if self._prev_key is None or cur_key != self._prev_key:
                emit_reasons.append(f"VETO_{veto_src}")
            if veto_src in ("RIPPLE", "ML_HAZARD", "DISAGREE"):
                reason_triggers.append(f"VETO_CONFLICT_{veto_src}")

        if hud.surface_type in _HAZARD_SURFACES:
            save_raw = True
            if conf < self.low_conf_thresh:
                reason_triggers.append("LOW_CONF_HAZARD")

        if not hud.rth_possible:
            reason_triggers.append("RTH_IMPOSSIBLE")
        if hud.pilot_pickup_required:
            reason_triggers.append("PILOT_PICKUP_REQUIRED")
        if decision.action == LandingAction.WAVE_OFF_CLIMB:
            reason_triggers.append("WAVE_OFF_CLIMB")
            save_raw = True
        if hud.alert_level in (AlertLevel.CRITICAL_PERCH_SEARCH, AlertLevel.TERMINAL_PERCH):
            reason_triggers.append(hud.alert_level.value)

        # Edge-trigger reasoning wake-ups (new condition or cooldown elapsed)
        reasoning_sig = tuple(dict.fromkeys(reason_triggers))
        new_reasoning = bool(reasoning_sig) and (
            reasoning_sig != self._prev_reasoning_sig
            or (t_mono_s - self._last_reasoning_s) >= self.reasoning_cooldown_s
        )
        all_reasons = tuple(dict.fromkeys(emit_reasons + (list(reasoning_sig) if new_reasoning else [])))
        if not all_reasons:
            return None  # Redundant frame -> dropped!

        needs_reasoning = new_reasoning
        self._prev_key = cur_key
        self._prev_reasoning_sig = reasoning_sig
        self._last_int_pct = cur_int_pct
        self._last_emit_s = t_mono_s
        if needs_reasoning:
            self._last_reasoning_s = t_mono_s
        self.emitted_frames += 1
        if save_raw:
            self.raw_saves += 1
        if needs_reasoning:
            self.reasoning_triggers += 1

        px = tuple(round(v, 3) for v in xyz_m)
        pt = tuple(round(v, 3) for v in hud.pickup_target_xyz) if hud.pickup_target_xyz is not None else None
        return WorldState(
            schema_version="1.0",
            flight_id=flight_id,
            t_mono_s=round(t_mono_s, 3),
            frame_convention=frame_convention,
            xyz_m=(px[0], px[1], px[2]),
            battery_pct=round(hud.battery_pct, 2),
            remaining_flight_s=round(hud.remaining_flight_s, 2),
            rth_dist_m=round(hud.rth_dist_m, 2),
            rth_battery_needed_pct=round(hud.rth_battery_needed_pct, 2),
            rth_margin_pct=round(hud.rth_battery_margin_pct, 2),
            rth_possible=hud.rth_possible,
            pilot_pickup_required=hud.pilot_pickup_required,
            pickup_target_xyz=(pt[0], pt[1], pt[2]) if pt is not None else None,
            surface_type=hud.surface_type.value,
            is_solid=hud.is_solid,
            confidence=round(conf, 3),
            dropout_ratio=round(report.dropout_ratio, 3) if report is not None else 0.0,
            porosity_ratio=round(report.porosity_ratio, 3) if report is not None else 0.0,
            sharpness_var=round(veto.sharpness_var, 2) if veto is not None else 0.0,
            water_depth_est_m=(round(veto.water_depth_est_m, 4) if (veto is not None and veto.water_depth_est_m is not None) else None),
            water_depth_regime=veto.water_depth_regime if veto is not None else "NONE",
            veto_source=veto_src,
            vetoed=vetoed,
            ige_spray_risk=bool(ige.spray_risk) if ige is not None else False,
            action=decision.action.value,
            alert_level=hud.alert_level.value,
            save_raw_frame=save_raw,
            needs_reasoning=needs_reasoning,
            trigger_reasons=all_reasons,
            depth_std_m=round(report.depth_std_m, 4) if report is not None else 0.0,
            slope_deg=round(report.slope_deg, 2) if report is not None else 0.0,
            nir_mean=round(report.nir_mean, 3) if report is not None else 0.5,
        )

    def stats(self) -> dict:
        dropped = self.total_frames - self.emitted_frames
        drop_pct = (100.0 * dropped / self.total_frames) if self.total_frames else 0.0
        return {
            "total_frames": self.total_frames,
            "emitted_packets": self.emitted_frames,
            "dropped_pct": round(drop_pct, 1),
            "raw_saves": self.raw_saves,
            "reasoning_triggers": self.reasoning_triggers,
        }
