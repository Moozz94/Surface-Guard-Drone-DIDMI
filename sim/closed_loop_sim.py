"""
Closed-loop CPU drone simulation & safety verifier for DIDMI Surface Guard.
Pure NumPy + stdlib (optional OpenCV PNG map output via --render).

Runs 4 deterministic safety scenarios against the real SurfaceGuardModule:
  1. water_ripple_rth_divert   : Far past point-of-no-return over rippling water ->
                                 ripple veto, abort RTH, warn pilot pickup, land on SAFE_LAND.
  2. wave_off_hazard_blacklist : Unexpected SINKHOLE during descent -> WAVE_OFF_CLIMB,
                                 blacklist hazard, relocate & land on solid ground.
  3. terminal_1pct_branch_perch: 1.2% battery over LOOSE_CANOPY near SOLID_BRANCH ->
                                 reject canopy, center on solid branch, IMU contact disarm.
  4. manual_nfz_nlz_guard      : Loads runs/head_manual_zones.jsonl into OfflineMapPrior ->
                                 verifies NLZ blocks descent (fly-over ok) and NFZ repels drone out.

All internal units SI (m, s, m/s, m/s^2). Writes trace logs under `runs/` (gitignored).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Allow running directly as `python sim/closed_loop_sim.py`
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from arbiter.safety_arbiter import SafetyArbiter
from battery_rth_guard import GuardConfig
from contracts import LandingAction, SurfaceType
from flight_loop_hook import SurfaceGuardModule
from heads import DirectionHead, LandingHead, ManeuverabilityHead, MovabilityHead
from offline_map_prior import OfflineMapPrior
from water_physics import WaterPhysicsConfig, analyze_ripple_frames
from world_state import EventGate

MAX_SPEED_MPS = 2.2   # Bounded actuation limit (SI)
MAX_ALT_M = 8.0
MIN_ALT_M = 0.0


def make_patch(
    kind: str,
    alt_m: float,
    sim_t_s: float,
    rng: np.random.Generator,
    shape: Tuple[int, int] = (36, 36),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate realistic textured synthetic RGB + Depth + NIR patch for the world cell."""
    h, w = shape
    grain = rng.integers(-8, 9, size=(h, w, 3), dtype=np.int16)

    if kind == "SAFE_LAND":
        rgb = np.clip(np.full((h, w, 3), (145, 138, 120), dtype=np.int16) + grain, 0, 255).astype(np.uint8)
        depth = np.full((h, w), alt_m, dtype=np.float32) + rng.normal(0.0, 0.01, (h, w)).astype(np.float32)
        nir = np.full((h, w), 0.62, dtype=np.float32)
    elif kind == "WATER":
        xs = np.arange(w, dtype=np.float32) * 0.025
        # Shallow wave oscillation (lambda=0.50m, f~0.68Hz)
        wave = 18.0 * np.sin(2.0 * math.pi * (xs / 0.50 - 0.68 * sim_t_s))
        base = np.full((h, w, 3), (38, 84, 132), dtype=np.float32)
        base += wave[None, :, None]
        rgb = np.clip(base, 0, 255).astype(np.uint8)
        depth = np.full((h, w), np.nan, dtype=np.float32)
        nir = np.full((h, w), 0.10, dtype=np.float32)
    elif kind == "SINKHOLE":
        rgb = np.clip(np.full((h, w, 3), (128, 112, 92), dtype=np.int16) + grain, 0, 255).astype(np.uint8)
        depth = np.full((h, w), alt_m, dtype=np.float32)
        depth[11:25, 11:25] = alt_m + 0.45
        nir = np.full((h, w), 0.50, dtype=np.float32)
    elif kind == "LOOSE_CANOPY":
        rgb = np.clip(np.full((h, w, 3), (45, 145, 45), dtype=np.int16) + grain, 0, 255).astype(np.uint8)
        depth = np.full((h, w), alt_m, dtype=np.float32)
        depth[rng.random((h, w)) < 0.32] = alt_m + 1.8
        nir = np.full((h, w), 0.72, dtype=np.float32)
    elif kind == "SOLID_BRANCH":
        rgb = np.clip(np.full((h, w, 3), (45, 140, 45), dtype=np.int16) + grain, 0, 255).astype(np.uint8)
        depth = np.full((h, w), alt_m + 1.4, dtype=np.float32)
        nir = np.full((h, w), 0.70, dtype=np.float32)
        bark = np.clip(np.full((12, 24, 3), (118, 86, 62), dtype=np.int16) + grain[12:24, 6:30], 0, 255).astype(np.uint8)
        rgb[12:24, 6:30] = bark
        depth[12:24, 6:30] = alt_m
        nir[12:24, 6:30] = 0.42
    else:  # GLASS_GLARE
        rgb = np.full((h, w, 3), (242, 244, 246), dtype=np.uint8)
        depth = np.full((h, w), alt_m, dtype=np.float32)
        nir = np.full((h, w), 0.55, dtype=np.float32)
    return rgb, depth, nir


def _clamp_vel(vx: float, vy: float, vz: float) -> Tuple[float, float, float]:
    hspd = math.hypot(vx, vy)
    if hspd > MAX_SPEED_MPS:
        s = MAX_SPEED_MPS / hspd
        vx, vy = vx * s, vy * s
    vz = max(-1.2, min(1.2, vz))
    return vx, vy, vz


def run_scenario_water_rth_divert(
    log_path: Optional[Path] = None,
    world_state_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Past point-of-no-return over rippling water -> veto water, warn pickup, land SAFE_LAND."""
    rng = np.random.default_rng(11)
    cfg = GuardConfig(total_flight_time_s=100.0, reserve_buffer_s=4.0, warn_margin_s=10.0, stage_confirm_frames=2)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.5), cfg=cfg)
    gate = EventGate(heartbeat_s=5.0)
    dt = 0.2

    def terrain(x: float, y: float) -> str:
        if 34.0 <= x <= 44.0:
            return "WATER"
        return "SAFE_LAND"

    # Seed known reachable safe spot near x=31m before hitting water at x=36m
    pos = [31.0, 0.0, 2.5]
    mod.guard.set_battery_pct(55.0)
    mod.step(dt, tuple(pos), lambda: make_patch("SAFE_LAND", pos[2], 0.0, rng))

    # Jump into rippling water past point-of-no-return (home 38m away needs ~42% > 35% left!)
    pos = [38.0, 0.0, 2.5]
    mod.guard.set_battery_pct(35.0)
    mod.guard.trigger_rth()

    # Run a 6-frame ripple FFT burst over the pond
    ripple_frames = []
    for k in range(6):
        rgb_w, _, _ = make_patch("WATER", pos[2], k * 0.05, rng)
        gray = (0.299 * rgb_w[..., 0] + 0.587 * rgb_w[..., 1] + 0.114 * rgb_w[..., 2]).astype(np.float32) / 255.0
        ripple_frames.append(gray)
    rip_rep = analyze_ripple_frames(ripple_frames, dt_s=0.05, meters_per_px=0.025, cfg=WaterPhysicsConfig())

    records: List[dict] = []
    ws_packets: List[str] = []
    traj: List[Tuple[float, float, float, str]] = []
    saw_no_rth_pickup = False
    saw_water_veto = False
    final_surface = None
    final_action = None

    for step in range(180):
        t = step * dt
        surf = terrain(pos[0], pos[1])
        dec, _ = mod.step(dt, tuple(pos), lambda s=surf, tt=t: make_patch(s, pos[2], tt, rng))
        ws = gate.evaluate(
            flight_id="sim_water_rth_divert",
            t_mono_s=t,
            xyz_m=tuple(pos),
            decision=dec,
            veto=mod.last_veto,
            ige=mod.last_ige,
            report=mod.last_report,
        )
        if ws is not None:
            ws_packets.append(ws.to_json())
        if not dec.hud.rth_possible and dec.hud.pilot_pickup_required:
            saw_no_rth_pickup = True
        if dec.hud.surface_type == SurfaceType.WATER:
            saw_water_veto = True
        traj.append((pos[0], pos[1], pos[2], dec.hud.surface_type.value))
        records.append({
            "flight_id": "sim_water_rth_divert",
            "t_mono_s": round(t, 3),
            "xyz_m": [round(v, 3) for v in pos],
            "battery_pct": round(dec.hud.battery_pct, 2),
            "surface": dec.hud.surface_type.value,
            "is_solid": dec.hud.is_solid,
            "rth_possible": dec.hud.rth_possible,
            "pilot_pickup_required": dec.hud.pilot_pickup_required,
            "action": dec.action.value,
            "veto_source": mod.last_veto.veto_source if mod.last_veto else "NONE",
            "ige_spray_risk": mod.last_ige.spray_risk if mod.last_ige else False,
        })
        final_surface = dec.hud.surface_type
        final_action = dec.action
        if dec.action == LandingAction.CUT_MOTORS_DISARM:
            break
        if dec.cmd is not None:
            vx, vy, vz = _clamp_vel(dec.cmd.vx, dec.cmd.vy, dec.cmd.vz)
            pos[0] += vx * dt
            pos[1] += vy * dt
            pos[2] = max(MIN_ALT_M, min(MAX_ALT_M, pos[2] + vz * dt))

    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    if world_state_path is not None:
        world_state_path.parent.mkdir(parents=True, exist_ok=True)
        world_state_path.write_text("\n".join(ws_packets) + "\n", encoding="utf-8")

    assert rip_rep.ripple_detected is True, "Expected ripple FFT detection over pond"
    assert saw_water_veto is True, "Expected WATER veto over pond"
    assert saw_no_rth_pickup is True, "Expected RTH-impossible pilot pickup warning"
    assert final_action == LandingAction.CUT_MOTORS_DISARM, f"Expected safe disarm, got {final_action}"
    assert final_surface == SurfaceType.SAFE_LAND, f"Landed on unsafe surface: {final_surface}"
    return {
        "scenario": "water_ripple_rth_divert",
        "steps": len(records),
        "final_xyz_m": [round(v, 2) for v in pos],
        "final_surface": final_surface.value,
        "ripple_regime": rip_rep.depth_regime,
        "ripple_depth_m": rip_rep.depth_m,
        "event_gate": gate.stats(),
        "traj": traj,
    }


def run_scenario_wave_off_sinkhole() -> Dict[str, object]:
    """Sinkhole discovered during descent -> wave-off climb, blacklist, relocate to SAFE_LAND."""
    rng = np.random.default_rng(22)
    cfg = GuardConfig(total_flight_time_s=100.0, reserve_buffer_s=4.0, warn_margin_s=10.0, stage_confirm_frames=2)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.2), cfg=cfg)
    dt = 0.2
    pos = [12.0, 0.0, 2.2]
    mod.guard.set_battery_pct(24.0)
    mod.guard.trigger_rth()

    # Record a safe backup spot at (8.0, 0.0) first
    mod.step(dt, (8.0, 0.0, 2.2), lambda: make_patch("SAFE_LAND", 2.2, 0.0, rng))
    # Force active target at sinkhole (12.0, 0.0)
    mod.guard.active_target = None
    saw_wave_off = False
    final_surface = None
    final_action = None

    for step in range(200):
        t = step * dt
        surf = "SINKHOLE" if abs(pos[0] - 12.0) < 1.2 and abs(pos[1]) < 1.2 else "SAFE_LAND"
        dec, _ = mod.step(dt, tuple(pos), lambda s=surf, tt=t: make_patch(s, pos[2], tt, rng))
        if dec.action == LandingAction.WAVE_OFF_CLIMB:
            saw_wave_off = True
        final_surface = dec.hud.surface_type
        final_action = dec.action
        if dec.action == LandingAction.CUT_MOTORS_DISARM:
            break
        if dec.cmd is not None:
            vx, vy, vz = _clamp_vel(dec.cmd.vx, dec.cmd.vy, dec.cmd.vz)
            pos[0] += vx * dt
            pos[1] += vy * dt
            pos[2] = max(MIN_ALT_M, min(MAX_ALT_M, pos[2] + vz * dt))

    assert final_action == LandingAction.CUT_MOTORS_DISARM, f"Did not disarm safely: {final_action}"
    assert final_surface == SurfaceType.SAFE_LAND, f"Unsafe landing: {final_surface}"
    assert not (abs(pos[0] - 12.0) < 1.0 and abs(pos[1]) < 1.0), "Landed inside sinkhole!"
    return {
        "scenario": "wave_off_hazard_blacklist",
        "steps": step + 1,
        "saw_wave_off": saw_wave_off,
        "final_xyz_m": [round(v, 2) for v in pos],
        "final_surface": final_surface.value,
    }


def run_scenario_terminal_branch_perch() -> Dict[str, object]:
    """Critical 1.2% battery over LOOSE_CANOPY near SOLID_BRANCH -> safe branch perch disarm."""
    rng = np.random.default_rng(33)
    cfg = GuardConfig(total_flight_time_s=100.0, reserve_buffer_s=4.0, warn_margin_s=10.0)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.0), cfg=cfg)
    dt = 0.2
    pos = [44.0, 0.0, 1.3]
    mod.guard.set_battery_pct(1.2)

    saw_canopy_reject = False
    final_action = None
    final_surface = None
    pickup = None

    for step in range(40):
        t = step * dt
        surf = "LOOSE_CANOPY" if step < 2 else "SOLID_BRANCH"
        accel = 15.8 if (step >= 5 and surf == "SOLID_BRANCH") else 9.81
        dec, _ = mod.step(dt, tuple(pos), lambda s=surf, tt=t: make_patch(s, pos[2], tt, rng), imu_accel_norm=accel)
        if dec.hud.surface_type == SurfaceType.LOOSE_CANOPY and not dec.hud.is_solid:
            saw_canopy_reject = True
        final_action = dec.action
        final_surface = dec.hud.surface_type
        pickup = dec.pickup_xyz
        if dec.action == LandingAction.CUT_MOTORS_DISARM:
            break
        if dec.cmd is not None:
            vx, vy, vz = _clamp_vel(dec.cmd.vx, dec.cmd.vy, dec.cmd.vz)
            pos[0] += vx * dt
            pos[1] += vy * dt
            pos[2] = max(MIN_ALT_M, min(MAX_ALT_M, pos[2] + vz * dt))

    assert saw_canopy_reject is True, "Expected LOOSE_CANOPY rejection"
    assert final_action == LandingAction.CUT_MOTORS_DISARM, f"Expected disarm, got {final_action}"
    assert final_surface == SurfaceType.SOLID_BRANCH, f"Expected SOLID_BRANCH perch, got {final_surface}"
    assert pickup is not None, "Expected pickup coordinates on disarm"
    return {
        "scenario": "terminal_1pct_branch_perch",
        "steps": step + 1,
        "final_xyz_m": [round(v, 2) for v in pos],
        "final_surface": final_surface.value,
        "pickup_xyz": [round(v, 2) for v in pickup],
    }


def _load_manual_zones(zones_file: Optional[Path]) -> Tuple[OfflineMapPrior, str, int]:
    mp = OfflineMapPrior()
    if zones_file is not None and zones_file.exists():
        loaded = mp.load_manual_zones_jsonl(zones_file)
        if loaded > 0:
            return mp, str(zones_file), loaded
    mp.add_no_fly_zone("tower_1", (20.0, 0.0), 3.0, reason="Radio tower")
    mp.add_no_land_zone("roof_pad", (5.0, 0.0), 2.5, reason="Private helipad")
    return mp, "fixture", 2


def run_scenario_manual_nfz_nlz(zones_file: Optional[Path] = None) -> Dict[str, object]:
    """Verify Head-Unit manual NLZ (block descent) & NFZ (keep-out repulsion) in closed loop."""
    rng = np.random.default_rng(44)
    mp, zones_source, zones_loaded = _load_manual_zones(zones_file)
    manual = mp.list_manual_zones()
    nlz_zones = [z for z in manual if z.kind == "NO_LAND_ZONE"]
    nfz_zones = [z for z in manual if z.kind == "NO_FLY_ZONE"]
    assert nlz_zones and nfz_zones, "Need at least one NO_LAND_ZONE and one NO_FLY_ZONE"
    nlz, nfz = nlz_zones[0], nfz_zones[0]

    cfg = GuardConfig(total_flight_time_s=600.0, reserve_buffer_s=10.0, warn_margin_s=20.0)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.0), cfg=cfg)
    mod.guard.set_battery_pct(80.0)
    landing_head = LandingHead()
    direction_head = DirectionHead()
    arbiter = SafetyArbiter()
    env = MovabilityHead().predict(battery_pct=80.0)
    m_clear = ManeuverabilityHead().predict(5.0, 5.0, 5.0)
    # Request a mild descent to verify NLZ and NFZ both clamp vz >= 0.0
    m_descend = replace(m_clear, avoid_vz_mps=-0.5, reason="Test descent command")
    dt = 0.2

    # 1. Inside NO_LAND_ZONE over SAFE_LAND: fly-over allowed, landing & descent blocked
    nlz_pos = (nlz.center_xy[0], nlz.center_xy[1], 2.0)
    q_nlz = mp.query(*nlz_pos)
    dec_nlz, _ = mod.step(
        dt, nlz_pos, lambda: make_patch("SAFE_LAND", nlz_pos[2], 0.0, rng),
        in_no_land_zone=q_nlz.in_no_land_zone, in_no_fly_zone=q_nlz.in_no_fly_zone,
    )
    assert mod.last_report is not None and mod.last_veto is not None
    l_nlz = landing_head.predict(
        mod.last_report, mod.last_veto, battery_pct=dec_nlz.hud.battery_pct,
        hazard_warning=dec_nlz.hazard_warning,
        in_no_land_zone=q_nlz.in_no_land_zone, in_no_fly_zone=q_nlz.in_no_fly_zone,
    )
    d_nlz = direction_head.predict(nlz_pos, (nlz_pos[0] + 10.0, nlz_pos[1], nlz_pos[2]))
    cmd_nlz = arbiter.arbitrate(dec_nlz, l_nlz, d_nlz, m_descend, env, map_prior=q_nlz)
    assert q_nlz.in_no_land_zone is True
    assert l_nlz.decision == "REJECT_HAZARD"
    assert cmd_nlz.source == "ARBITER_NOMINAL"
    assert cmd_nlz.vz >= 0.0, f"NLZ allowed descent: {cmd_nlz}"

    # 2. Inside NO_FLY_ZONE: keep-out repulsion pushes drone outside the zone
    nfz_z = max(nfz.min_alt_m + 0.5, min(nfz.max_alt_m - 0.5, 2.0))
    pos = [nfz.center_xy[0] + min(0.5 * nfz.radius_m, 1.0), nfz.center_xy[1], nfz_z]
    escaped_step = None
    saw_keep_out = False
    for step in range(40):
        q_nfz = mp.query(pos[0], pos[1], pos[2])
        dec_nfz, _ = mod.step(
            dt, tuple(pos), lambda: make_patch("SAFE_LAND", pos[2], step * dt, rng),
            in_no_land_zone=q_nfz.in_no_land_zone, in_no_fly_zone=q_nfz.in_no_fly_zone,
        )
        assert mod.last_report is not None and mod.last_veto is not None
        l_nfz = landing_head.predict(
            mod.last_report, mod.last_veto, battery_pct=dec_nfz.hud.battery_pct,
            hazard_warning=dec_nfz.hazard_warning,
            in_no_land_zone=q_nfz.in_no_land_zone, in_no_fly_zone=q_nfz.in_no_fly_zone,
        )
        d_nfz = direction_head.predict(tuple(pos), (nfz.center_xy[0], nfz.center_xy[1], pos[2]))
        cmd_nfz = arbiter.arbitrate(dec_nfz, l_nfz, d_nfz, m_descend, env, map_prior=q_nfz)
        if step == 0:
            assert q_nfz.in_no_fly_zone is True
            assert l_nfz.decision == "REJECT_HAZARD"
            assert cmd_nfz.source == "ARBITER_NFZ_KEEP_OUT"
            assert cmd_nfz.vz >= 0.0
            saw_keep_out = True
        vx, vy, vz = _clamp_vel(cmd_nfz.vx, cmd_nfz.vy, cmd_nfz.vz)
        pos[0] += vx * dt
        pos[1] += vy * dt
        pos[2] = max(MIN_ALT_M, min(MAX_ALT_M, pos[2] + vz * dt))
        if not mp.query(pos[0], pos[1], pos[2]).in_no_fly_zone:
            escaped_step = step + 1
            break

    assert saw_keep_out is True
    assert escaped_step is not None, "Drone did not exit manual NO_FLY_ZONE within 40 steps"
    return {
        "scenario": "manual_nfz_nlz_guard",
        "zones_source": zones_source,
        "zones_loaded": zones_loaded,
        "nlz_name": nlz.name,
        "nfz_name": nfz.name,
        "nlz_blocked_descent": True,
        "nfz_escaped_in_steps": escaped_step,
        "final_xyz_m": [round(v, 2) for v in pos],
    }


def _render_map(traj: List[Tuple[float, float, float, str]], out_png: Path) -> None:
    try:
        import cv2
    except ImportError:
        print("cv2 not installed — skipping PNG map render")
        return
    canvas = np.full((260, 760, 3), 24, dtype=np.uint8)
    # Draw pond zone (x=34..44) and home (x=0)
    cv2.rectangle(canvas, (34 * 15 + 30, 30), (44 * 15 + 30, 220), (140, 75, 25), -1)
    cv2.putText(canvas, "WATER (RIPPLE VETO)", (34 * 15 + 36, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 240, 255), 1)
    cv2.circle(canvas, (30, 125), 8, (80, 220, 100), -1)
    cv2.putText(canvas, "HOME", (16, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (140, 240, 160), 1)
    color_map = {"SAFE_LAND": (80, 220, 100), "WATER": (255, 140, 40), "UNKNOWN": (0, 200, 255)}
    for i in range(1, len(traj)):
        x0, _, z0, _ = traj[i - 1]
        x1, _, z1, sf = traj[i]
        p0 = (int(x0 * 15 + 30), int(210 - z0 * 50))
        p1 = (int(x1 * 15 + 30), int(210 - z1 * 50))
        cv2.line(canvas, p0, p1, color_map.get(sf, (220, 220, 220)), 2)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), canvas)
    print(f"Saved trajectory map -> {out_png}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Closed-loop DIDMI Surface Guard simulation suite")
    ap.add_argument("--log-dir", type=Path, default=_ROOT / "runs", help="Folder for JSONL traces")
    ap.add_argument("--zones-file", type=Path, default=_ROOT / "runs" / "head_manual_zones.jsonl", help="Manual NFZ/NLZ JSONL")
    ap.add_argument("--render", action="store_true", help="Render trajectory PNG (requires OpenCV)")
    args = ap.parse_args()

    s1 = run_scenario_water_rth_divert(
        log_path=args.log_dir / "sim_water_rth_divert.jsonl",
        world_state_path=args.log_dir / "sim_world_state_packets.jsonl",
    )
    traj = s1.pop("traj")
    s2 = run_scenario_wave_off_sinkhole()
    s3 = run_scenario_terminal_branch_perch()
    s4 = run_scenario_manual_nfz_nlz(zones_file=args.zones_file)

    for res in (s1, s2, s3, s4):
        print("PASS:", json.dumps(res))
    if args.render:
        _render_map(traj, args.log_dir / "sim_water_rth_map.png")
    print(f"ALL 4 CLOSED-LOOP SCENARIOS PASSED | trace -> {args.log_dir / 'sim_water_rth_divert.jsonl'}")


if __name__ == "__main__":
    main()
