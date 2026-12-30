"""Verification suite for Phase 5A (4 split micro-heads + SafetyArbiter) & 5B (OfflineMapPrior)."""
import tempfile
from pathlib import Path

import numpy as np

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
    assert l_out.decision == "SAFE_LAND"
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

    # Non-finite clearance must fail-safe to brake + climb
    m_nan = ManeuverabilityHead().predict(float("nan"), 5.0, 5.0)
    assert m_nan.urgency == 1.0 and m_nan.avoid_vz_mps > 0.0


def test_landing_head_perch_reject_and_escalate_paths():
    det = SurfaceDetector()
    cfg = WaterPhysicsConfig()

    # Elevated SOLID_BRANCH -> ALLOW_PERCH_ONLY -> PERCH_BRANCH at <=3%, REJECT_HAZARD above 3%
    rgb_br, d_br, nir_br = _patch((45, 140, 45), 2.8, 0.70)
    rgb_br[12:24, 6:30] = (118, 86, 62)
    d_br[12:24, 6:30] = 1.20
    nir_br[12:24, 6:30] = 0.42
    br_rep = det.analyze(rgb_br, d_br, nir_br, altitude_m=1.2, stage=DescentStage.STAGE_2_VERIFY)
    br_veto = apply_safety_veto(br_rep, sharpness_var=80.0, cfg=cfg)
    assert br_veto.verdict == "ALLOW_PERCH_ONLY"
    assert LandingHead().predict(br_rep, br_veto, battery_pct=2.0).decision == "PERCH_BRANCH"
    assert LandingHead().predict(br_rep, br_veto, battery_pct=40.0).decision == "REJECT_HAZARD"

    # Blurry SAFE_LAND -> SHARPNESS veto -> ESCALATE_LLM
    safe_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)
    blur_veto = apply_safety_veto(safe_rep, sharpness_var=0.0, cfg=cfg)
    assert LandingHead().predict(safe_rep, blur_veto, battery_pct=60.0).decision == "ESCALATE_LLM"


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


def test_closed_loop_sim_manual_nfz_nlz_scenario():
    from sim.closed_loop_sim import run_scenario_manual_nfz_nlz

    with tempfile.TemporaryDirectory() as td:
        zfile = Path(td) / "head_manual_zones.jsonl"
        mp = OfflineMapPrior()
        mp.add_no_fly_zone("nfz_test", (12.0, 3.0), 3.0, reason="Test tower")
        mp.add_no_land_zone("nlz_test", (4.0, -1.0), 2.5, reason="Test pad")
        mp.save_manual_zones_jsonl(zfile)

        res = run_scenario_manual_nfz_nlz(zones_file=zfile)
        assert res["zones_loaded"] == 2
        assert res["nlz_blocked_descent"] is True
        assert res["nfz_escaped_in_steps"] >= 1
