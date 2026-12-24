"""Lean automated verification suite for didmi-surface-guard."""
import numpy as np

from contracts import AlertLevel, DescentStage, LandingAction, SurfaceType
from surface_detector import SurfaceDetector
from battery_rth_guard import BatteryRTHGuard, GuardConfig
from flight_loop_hook import SurfaceGuardModule
from ui_hud import format_hud_text


def _patch(rgb_val, depth_val, nir_val, shape=(36, 36)):
    return (
        np.full((*shape, 3), rgb_val, dtype=np.uint8),
        np.full(shape, depth_val, dtype=np.float32),
        np.full(shape, nir_val, dtype=np.float32),
    )


def test_loose_canopy_rejected_and_solid_wood_branch_accepted():
    det = SurfaceDetector()
    rng = np.random.default_rng(3)

    # 1. Porous leafy canopy (deep fall-through gaps) -> MUST REJECT
    rgb_leaf, d_leaf, nir_leaf = _patch((45, 145, 45), 1.4, 0.72)
    d_leaf[rng.random(d_leaf.shape) < 0.30] = 3.2
    rep_leaf = det.analyze(rgb_leaf, d_leaf, nir_leaf, altitude_m=1.4, stage=DescentStage.STAGE_2_VERIFY)
    assert rep_leaf.surface_type == SurfaceType.LOOSE_CANOPY
    assert not rep_leaf.is_solid
    assert not rep_leaf.safe_for_perch

    # 2. Solid brown wooden branch -> MUST ACCEPT AS SOLID_BRANCH
    det.reset_temporal()
    rgb_br, d_br, nir_br = _patch((45, 140, 45), 2.8, 0.70)
    rgb_br[12:24, 6:30] = (118, 86, 62)
    d_br[12:24, 6:30] = 1.20
    nir_br[12:24, 6:30] = 0.42
    rep_br = det.analyze(rgb_br, d_br, nir_br, altitude_m=1.2, stage=DescentStage.STAGE_2_VERIFY)
    assert rep_br.surface_type == SurfaceType.SOLID_BRANCH
    assert rep_br.is_solid
    assert rep_br.safe_for_perch
    assert rep_br.perch_priority == 2


def test_stage3_propwash_catches_still_water_and_stage2_catches_sinkhole():
    det = SurfaceDetector()

    # Sinkhole concavity caught in Stage 2
    rgb_s, d_s, nir_s = _patch((130, 115, 95), 1.20, 0.50)
    d_s[11:25, 11:25] = 1.55
    rep_s = det.analyze(rgb_s, d_s, nir_s, altitude_m=1.20, stage=DescentStage.STAGE_2_VERIFY)
    assert rep_s.surface_type == SurfaceType.SINKHOLE
    assert not rep_s.is_solid

    # Still deceptive water caught by Stage 3 propwash ripples
    det.reset_temporal()
    rgb1, d1, nir1 = _patch((110, 115, 115), 0.60, 0.32)
    det.analyze(rgb1, d1, nir1, altitude_m=0.60, stage=DescentStage.STAGE_3_SOLIDITY)
    rng = np.random.default_rng(42)
    rgb2 = np.clip(rgb1.astype(np.int16) + rng.integers(-40, 41, size=rgb1.shape), 0, 255).astype(np.uint8)
    d2 = d1 + rng.normal(0.0, 0.08, size=d1.shape).astype(np.float32)
    rep_w = det.analyze(rgb2, d2, nir1, altitude_m=0.55, stage=DescentStage.STAGE_3_SOLIDITY)
    assert rep_w.surface_type == SurfaceType.WATER
    assert not rep_w.is_solid


def test_per_1pct_drop_triggers_recalc_warning_and_rth_hud():
    det = SurfaceDetector()
    guard = BatteryRTHGuard(
        home_xyz=(0.0, 0.0, 2.0),
        cfg=GuardConfig(total_flight_time_s=100.0, reserve_buffer_s=4.0, warn_margin_s=10.0),
    )

    guard.set_battery_pct(50.4)
    rgb_bad, d_bad, nir_bad = _patch((80, 80, 80), np.nan, 0.10)
    bad_rep = det.analyze(rgb_bad, d_bad, nir_bad, altitude_m=2.0, stage=DescentStage.CRUISE)
    guard.update(0.1, (5.0, 0.0, 2.0), bad_rep)

    # Cross 50% -> 49.x% checkpoint
    dec = guard.update(0.6, (10.0, 0.0, 2.0), bad_rep)
    assert dec.request_camera_rescan is True
    assert dec.hud.alert_level == AlertLevel.PREDICTION_UNCERTAIN
    assert dec.hud.rth_dist_m >= 9.9
    assert dec.hud.rth_battery_needed_pct > 0.0
    assert "RTH HOME" in format_hud_text(dec.hud)


def test_flight_loop_hook_retakes_multiframe_photo_on_rescan():
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=100.0))
    calls = {"count": 0}

    def fake_cam():
        calls["count"] += 1
        return _patch((80, 80, 80), np.nan, 0.10)

    mod.guard.set_battery_pct(50.2)
    dec1, _ = mod.step(dt=0.5, drone_xyz=(6.0, 0.0, 2.0), capture_fn=fake_cam)
    assert calls["count"] == 1
    assert dec1.request_camera_rescan is True

    # Next step should automatically capture 3 fresh frames for median recalculation
    mod.step(dt=0.5, drone_xyz=(6.5, 0.0, 2.0), capture_fn=fake_cam)
    assert calls["count"] == 4


def test_1pct_terminal_perches_on_solid_branch_and_disarms():
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=100.0))

    rgb_br, d_br, nir_br = _patch((45, 140, 45), 2.8, 0.70)
    rgb_br[12:24, 6:30] = (118, 86, 62)
    d_br[12:24, 6:30] = 1.15
    nir_br[12:24, 6:30] = 0.42
    br_rep = det.analyze(rgb_br, d_br, nir_br, altitude_m=1.15, stage=DescentStage.STAGE_3_SOLIDITY)

    guard.set_battery_pct(0.9)
    dec1 = guard.update(0.1, (20.0, 0.0, 1.15), br_rep, imu_accel_norm=9.81)
    assert dec1.action == LandingAction.EMERGENCY_PERCH_DESCENT

    dec2 = guard.update(0.1, (20.0, 0.0, 0.95), br_rep, imu_accel_norm=15.8)
    assert dec2.action == LandingAction.CUT_MOTORS_DISARM
    assert dec2.pickup_xyz == (20.0, 0.0, 0.95)
