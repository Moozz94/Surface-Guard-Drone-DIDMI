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


def test_every_1pct_drop_triggers_automatic_rescan():
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=100.0))
    ok_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)

    # Non-checkpoint integer drop (77% -> 76%) must still trigger automatic rescan
    guard.set_battery_pct(77.2)
    guard.update(0.05, (2.0, 0.0, 2.0), ok_rep)
    dec = guard.update(0.5, (2.5, 0.0, 2.0), ok_rep)
    assert dec.request_camera_rescan is True
    assert dec.action == LandingAction.RESCAN_RECALCULATE


def test_cannot_rth_warns_pilot_and_diverts_to_safe_pickup_spot():
    det = SurfaceDetector()
    guard = BatteryRTHGuard(
        home_xyz=(0.0, 0.0, 2.0),
        cfg=GuardConfig(total_flight_time_s=100.0, reserve_buffer_s=4.0, warn_margin_s=10.0),
    )
    safe_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)
    water_rep = det.analyze(*_patch((40, 85, 135), np.nan, 0.10), altitude_m=2.0, stage=DescentStage.CRUISE)

    # Discover a safe landing area far from home, then fly over water 2m past it
    guard.set_battery_pct(60.0)
    guard.update(0.1, (38.0, 0.0, 2.0), safe_rep)

    # Even if RTH was triggered, battery (40%) < RTH required (~43.2%) -> MUST abort RTH & warn pilot for pickup
    guard.trigger_rth()
    guard.set_battery_pct(40.0)
    dec = guard.update(0.1, (40.0, 0.0, 2.0), water_rep)
    assert dec.hud.rth_possible is False
    assert dec.hud.pilot_pickup_required is True
    assert dec.hud.alert_level == AlertLevel.SAFE_LAND_DIVERT
    assert dec.action == LandingAction.TRANSIT_TO_SPOT
    assert dec.target_xyz == (38.0, 0.0, 2.0)
    assert dec.pickup_xyz == (38.0, 0.0, 2.0)
    assert "PILOT PICKUP REQUIRED" in format_hud_text(dec.hud)
    assert "CANNOT RTH" in format_hud_text(dec.hud)


def test_water_ripple_dispersion_shallow_and_deep_saturation():
    import math
    from water_physics import WaterPhysicsConfig, analyze_ripple_frames, solve_water_depth_m

    cfg = WaterPhysicsConfig()
    # Ground-truth shallow wave: lambda=0.5m, h=0.05m -> compute exact dispersion freq
    lam = 0.50
    h_true = 0.05
    k = 2.0 * math.pi / lam
    omega = math.sqrt((cfg.gravity_mps2 * k + (cfg.surface_tension_n_m / cfg.water_density_kg_m3) * k**3) * math.tanh(k * h_true))
    f_true = omega / (2.0 * math.pi)
    h_est, regime = solve_water_depth_m(f_true, lam, cfg)
    assert regime == "SHALLOW_RESOLVED"
    assert h_est is not None and abs(h_est - h_true) < 1e-4

    # Deep-water saturation must return None, never a fabricated depth
    f_deep = math.sqrt(cfg.gravity_mps2 * k) / (2.0 * math.pi)
    h_deep, regime_deep = solve_water_depth_m(f_deep, lam, cfg)
    assert regime_deep == "DEEP_OR_SATURATED"
    assert h_deep is None

    # Synthetic traveling wave FFT test (12 frames, dt=0.05s, m/px=0.025 -> 1.6m field)
    dt_s, m_per_px = 0.05, 0.025
    xs = np.arange(64, dtype=np.float32) * m_per_px
    frames = []
    for i in range(12):
        wave = 0.5 + 0.15 * np.sin(2.0 * math.pi * (xs / lam - f_true * i * dt_s))
        frames.append(np.tile(wave, (64, 1)).astype(np.float32))
    rep = analyze_ripple_frames(frames, dt_s, m_per_px, cfg)
    assert rep.ripple_detected is True
    assert rep.wavelength_m > 0.0 and rep.freq_hz > 0.0

    # Flat static frames -> no ripple
    still = [np.full((32, 32), 0.5, dtype=np.float32) for _ in range(6)]
    assert analyze_ripple_frames(still, 0.05, 0.02, cfg).ripple_detected is False


def test_ige_water_advisory_and_non_negotiable_veto_gate():
    from water_physics import (
        RippleReport,
        WaterPhysicsConfig,
        apply_safety_veto,
        compute_image_sharpness,
        estimate_ige_water_advisory,
    )

    cfg = WaterPhysicsConfig(rotor_radius_m=0.12, min_water_clearance_m=1.0)
    # Too low over water -> spray risk, speed cap 0.0 (climb clear!)
    low_ige = estimate_ige_water_advisory(0.30, cfg)
    assert low_ige.advisory_only is True
    assert low_ige.spray_risk is True
    assert low_ige.recommended_max_speed_mps == 0.0
    assert 0.55 <= low_ige.hover_power_factor <= 1.0

    # Safe altitude over water -> capped advisory, no spray risk
    hi_ige = estimate_ige_water_advisory(2.0, cfg)
    assert hi_ige.spray_risk is False
    assert hi_ige.recommended_max_speed_mps == cfg.max_advisory_speed_mps

    # Sharpness check: flat blurry frame vetoed; textured sharp frame passes
    det = SurfaceDetector()
    safe_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.STAGE_2_VERIFY)
    blur_v = apply_safety_veto(safe_rep, sharpness_var=0.0, cfg=cfg)
    assert blur_v.vetoed is True and blur_v.veto_source == "SHARPNESS"

    # Ripple ALWAYS vetoes landing even if depth says SAFE_LAND and ML says SAFE_LAND 0.99!
    ripple = RippleReport(True, 1.5, 0.4, 0.04, "SHALLOW_RESOLVED", 0.08, "Shallow ripple detected")
    rip_v = apply_safety_veto(
        safe_rep, sharpness_var=120.0, ripple=ripple,
        advisor_label=SurfaceType.SAFE_LAND, advisor_conf=0.99, cfg=cfg,
    )
    assert rip_v.vetoed is True and rip_v.veto_source == "RIPPLE"
    assert rip_v.final_surface == SurfaceType.WATER
    assert rip_v.water_depth_est_m == 0.04

    # ML low-confidence hazard vetoes immediately even when depth looks flat
    ml_v = apply_safety_veto(
        safe_rep, sharpness_var=120.0,
        advisor_label=SurfaceType.GLASS_GLARE, advisor_conf=0.45, cfg=cfg,
    )
    assert ml_v.vetoed is True and ml_v.veto_source == "ML_HAZARD"

    # Agreement on sharp, ripple-free SAFE_LAND clears landing
    ok_v = apply_safety_veto(
        safe_rep, sharpness_var=120.0,
        advisor_label=SurfaceType.SAFE_LAND, advisor_conf=0.95, cfg=cfg,
    )
    assert ok_v.verdict == "ALLOW_LAND" and ok_v.vetoed is False

    # Sharpness helper returns higher score for checkerboard than flat frame
    flat = np.full((32, 32, 3), 120, dtype=np.uint8)
    cb = np.indices((32, 32)).sum(axis=0) % 2 * 255
    assert compute_image_sharpness(cb.astype(np.uint8)) > compute_image_sharpness(flat)


def test_flight_loop_hook_enforces_non_negotiable_veto():
    rng = np.random.default_rng(1)
    textured = np.clip(
        np.full((36, 36, 3), (145, 138, 120), dtype=np.int16) + rng.integers(-10, 11, size=(36, 36, 3)),
        0, 255,
    ).astype(np.uint8)
    depth = np.full((36, 36), 2.0, dtype=np.float32)
    nir = np.full((36, 36), 0.62, dtype=np.float32)

    # Advisor flags WATER (0.50) -> hook MUST veto flat land down to WATER (non-solid) + populate IGE
    mod = SurfaceGuardModule(
        home_xyz=(0.0, 0.0, 2.0),
        cfg=GuardConfig(total_flight_time_s=100.0),
        advisor_fn=lambda _rgb: (SurfaceType.WATER, 0.50),
    )
    dec, _ = mod.step(dt=0.1, drone_xyz=(2.0, 0.0, 2.0), capture_fn=lambda: (textured, depth, nir))
    assert mod.last_veto is not None and mod.last_veto.vetoed is True
    assert dec.hud.surface_type == SurfaceType.WATER
    assert dec.hud.is_solid is False
    assert mod.last_ige is not None and mod.last_ige.advisory_only is True

    # Crashing advisor must fail-safe to UNKNOWN veto
    mod_err = SurfaceGuardModule(
        home_xyz=(0.0, 0.0, 2.0),
        cfg=GuardConfig(total_flight_time_s=100.0),
        advisor_fn=lambda _rgb: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    dec_err, _ = mod_err.step(dt=0.1, drone_xyz=(2.0, 0.0, 2.0), capture_fn=lambda: (textured, depth, nir))
    assert mod_err.last_veto is not None and mod_err.last_veto.vetoed is True
    assert dec_err.hud.surface_type == SurfaceType.UNKNOWN
    assert dec_err.hud.is_solid is False


def test_world_state_event_gate_filters_redundant_and_triggers_reasoning():
    import json
    from world_state import EventGate
    from water_physics import VetoDecision

    rng = np.random.default_rng(9)
    textured = np.clip(
        np.full((36, 36, 3), (145, 138, 120), dtype=np.int16) + rng.integers(-10, 11, size=(36, 36, 3)),
        0, 255,
    ).astype(np.uint8)
    depth = np.full((36, 36), 2.0, dtype=np.float32)
    nir = np.full((36, 36), 0.62, dtype=np.float32)

    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=100.0))
    mod.guard.set_battery_pct(80.8)
    gate = EventGate(heartbeat_s=5.0)

    # First nominal frame -> emitted (STATE_CHANGE), NO LLM reasoning wake-up
    d1, _ = mod.step(0.1, (1.0, 0.0, 2.0), lambda: (textured, depth, nir))
    ws1 = gate.evaluate("f1", 0.1, (1.0, 0.0, 2.0), d1, veto=mod.last_veto)
    assert ws1 is not None and ws1.needs_reasoning is False
    assert json.loads(ws1.to_json())["schema_version"] == "1.0"

    # Immediate duplicate nominal frame -> DROPPED!
    d2, _ = mod.step(0.1, (1.0, 0.0, 2.0), lambda: (textured, depth, nir))
    ws2 = gate.evaluate("f1", 0.2, (1.0, 0.0, 2.0), d2, veto=mod.last_veto)
    assert ws2 is None

    # 1% battery drop in nominal cruise -> emitted for telemetry, still NO LLM wake-up
    mod.guard.set_battery_pct(80.1)
    d3, _ = mod.step(0.2, (1.0, 0.0, 2.0), lambda: (textured, depth, nir))
    ws3 = gate.evaluate("f1", 0.4, (1.0, 0.0, 2.0), d3, veto=mod.last_veto)
    assert ws3 is not None and "BATT_1PCT_DROP" in ws3.trigger_reasons
    assert ws3.needs_reasoning is False

    # Ripple veto conflict -> emitted, raw saved, AND wakes up reasoning LLM!
    rip_veto = VetoDecision("VETO_REJECT", SurfaceType.WATER, True, "RIPPLE", 100.0, 0.05, "SHALLOW_RESOLVED", "ripple")
    ws4 = gate.evaluate("f1", 0.6, (1.0, 0.0, 2.0), d3, veto=rip_veto)
    assert ws4 is not None and ws4.save_raw_frame is True and ws4.needs_reasoning is True
    assert "VETO_CONFLICT_RIPPLE" in ws4.trigger_reasons
    assert gate.stats()["total_frames"] == 4
    assert gate.stats()["emitted_packets"] == 3


def test_tiny_decision_mlp_int8_and_veto_authority():
    import tempfile
    from pathlib import Path
    from decision_model import (
        FEATURE_DIM,
        TinyDecisionMLP,
        extract_features,
        save_decision_model_npz,
    )
    from water_physics import RippleReport, apply_safety_veto

    rng = np.random.default_rng(5)
    w1 = rng.normal(0.0, 0.3, (FEATURE_DIM, 24)).astype(np.float32)
    b1 = np.zeros(24, dtype=np.float32)
    w2 = rng.normal(0.0, 0.3, (24, 3)).astype(np.float32)
    b2 = np.array([2.0, -1.0, -1.0], dtype=np.float32)  # biases toward LAND_CANDIDATE

    with tempfile.TemporaryDirectory() as td:
        fp = save_decision_model_npz(Path(td) / "fp32.npz", w1, b1, w2, b2, int8=False)
        q8 = save_decision_model_npz(Path(td) / "int8.npz", w1, b1, w2, b2, int8=True)
        assert q8.stat().st_size <= 5000, f"INT8 model unexpectedly large: {q8.stat().st_size}"

        m_fp, m_q8 = TinyDecisionMLP.load_npz(fp), TinyDecisionMLP.load_npz(q8)
        feat = extract_features(
            np.array([0.0, 0.0, 0.0, 0.96, 0.01, 0.01, 0.02], dtype=np.float32),
            depth_dropout=0.02, depth_porosity=0.01, depth_std_m=0.01, slope_deg=2.0,
            sharpness_var=140.0, ripple_detected=False, nir_mean=0.60, battery_pct=75.0, rth_margin_pct=40.0,
        )
        o_fp, o_q8 = m_fp.predict(feat), m_q8.predict(feat)
        assert o_fp.class_id == o_q8.class_id

        # Non-negotiable safety rule: even if MLP says LAND_CANDIDATE, ripple veto MUST still reject!
        det = SurfaceDetector()
        safe_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.STAGE_2_VERIFY)
        rip = RippleReport(True, 1.2, 0.5, 0.05, "SHALLOW_RESOLVED", 0.08, "ripple")
        veto = apply_safety_veto(safe_rep, sharpness_var=120.0, ripple=rip)
        assert o_q8.label == "LAND_CANDIDATE" and veto.vetoed is True and veto.final_surface == SurfaceType.WATER


def test_brown_sloped_dirt_not_misclassified_as_solid_branch():
    """Dry brown sloped hillside (depth_std > 0.14m) must classify as UNSAFE_ROUGH, never SOLID_BRANCH."""
    det = SurfaceDetector()
    h, w = 36, 36
    rng = np.random.default_rng(19)
    rgb = np.clip(
        np.full((h, w, 3), (125, 92, 68), dtype=np.int16) + rng.integers(-6, 7, size=(h, w, 3)),
        0, 255,
    ).astype(np.uint8)
    # 22-degree continuous sloped hillside (depth_std > 0.16m)
    xs = np.linspace(-0.7, 0.7, w, dtype=np.float32)
    depth = np.tile(2.0 + 0.40 * xs, (h, 1)).astype(np.float32)
    nir = np.full((h, w), 0.42, dtype=np.float32)

    rep = det.analyze(rgb, depth, nir, altitude_m=2.0, stage=DescentStage.STAGE_1_SCREEN)
    assert rep.surface_type == SurfaceType.UNSAFE_ROUGH, f"Expected UNSAFE_ROUGH, got {rep.surface_type}"
    assert rep.surface_type != SurfaceType.SOLID_BRANCH


def test_smooth_water_not_masked_by_sharpness_veto():
    """Featureless calm water (sharpness=0) must remain WATER/DEPTH veto, never UNKNOWN/SHARPNESS."""
    from water_physics import WaterPhysicsConfig, apply_safety_veto

    det = SurfaceDetector()
    rep_w = det.analyze(*_patch((35, 80, 130), np.nan, 0.10), altitude_m=2.0, stage=DescentStage.CRUISE)
    v = apply_safety_veto(rep_w, sharpness_var=0.0, cfg=WaterPhysicsConfig())
    assert v.vetoed is True
    assert v.final_surface == SurfaceType.WATER
    assert v.veto_source in ("DEPTH", "RIPPLE")


def test_flight_loop_hook_runs_4frame_ripple_fft_and_sets_ripple_veto():
    """SurfaceGuardModule must capture 4 frames when ripple FFT params are supplied and propagate RIPPLE veto."""
    import math
    cfg = GuardConfig(total_flight_time_s=100.0)
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 1.5), cfg=cfg)
    mod.guard.stage = DescentStage.STAGE_3_SOLIDITY  # Low-alt solidity test

    frame_idx = {"i": 0}
    dt_s, m_per_px = 0.05, 0.025
    xs = np.arange(36, dtype=np.float32) * m_per_px

    def wave_cam():
        t = frame_idx["i"] * dt_s
        frame_idx["i"] += 1
        wave = 25.0 * np.sin(2.0 * math.pi * (xs / 0.50 - 0.68 * t))
        rgb = np.clip(np.full((36, 36, 3), (120, 118, 115), dtype=np.float32) + wave[None, :, None], 0, 255).astype(np.uint8)
        depth = np.full((36, 36), 0.65, dtype=np.float32)
        nir = np.full((36, 36), 0.45, dtype=np.float32)
        return rgb, depth, nir

    dec, _ = mod.step(
        dt=0.1, drone_xyz=(2.0, 0.0, 0.65), capture_fn=wave_cam,
        frame_dt_s=dt_s, meters_per_px=m_per_px,
    )
    assert frame_idx["i"] == 4
    assert mod.last_veto is not None and mod.last_veto.veto_source == "RIPPLE"
    assert dec.hud.surface_type == SurfaceType.WATER


def test_home_spot_never_evicted_after_20_spots_and_hazard_zones_logged():
    """Home spot must survive >12 discovered spots; hazards must emit structured HazardZoneRecords."""
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    ok_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)
    mud_rep = det.analyze(*_patch((70, 68, 50), 2.0, 0.25), altitude_m=2.0, stage=DescentStage.CRUISE)

    for i in range(1, 21):
        guard.update(0.1, (float(i * 3), 0.0, 2.0), ok_rep)

    # Home (0,0) must still be retrievable when near origin
    best = guard._best_spot((0.2, 0.0, 2.0), allow_perch=False)
    assert best is not None and best.xyz == (0.0, 0.0, 2.0)

    # Mud hazard must log a structured HazardZoneRecord + emit hazard_warning
    dec = guard.update(0.1, (65.0, 0.0, 2.0), mud_rep)
    assert dec.hazard_warning is not None
    assert dec.hazard_warning.surface_type == SurfaceType.MUD_SWAMP
    assert len(guard.hazard_zones) >= 1


def test_rth_backtracks_path_memory_breadcrumbs():
    """RTH transit should follow recorded path_memory breadcrumbs back rather than cutting straight."""
    det = SurfaceDetector()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    ok_rep = det.analyze(*_patch((145, 138, 120), 2.0, 0.62), altitude_m=2.0, stage=DescentStage.CRUISE)

    # Record an L-shaped breadcrumb path: (0,0) -> (10,0) -> (10,10)
    guard.path_memory = [(0.0, 0.0, 2.0), (10.0, 0.0, 2.0), (10.0, 10.0, 2.0)]
    guard.trigger_rth()
    dec = guard.update(0.1, (10.0, 12.0, 2.0), ok_rep)
    assert dec.action == LandingAction.TRANSIT_TO_SPOT
    assert dec.cmd is not None
    # Must steer south toward (10, 10) first (vy < 0, |vx| near 0), NOT diagonally toward (0, 0)!
    assert dec.cmd.vy < -0.5 and abs(dec.cmd.vx) < 0.2


def test_qlora_dataset_never_approves_land_ok_on_solid_branch():
    """Regression test for Bug #6: SOLID_BRANCH at normal battery must NEVER be labeled LAND_OK."""
    import json, tempfile
    from pathlib import Path
    from training.qlora_worldstate_qwen import generate_balanced_dataset

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "sft.jsonl"
        generate_balanced_dataset(p, count=250, seed=7)
        for line in p.read_text(encoding="utf-8").splitlines():
            msgs = json.loads(line)["messages"]
            inp = json.loads(msgs[1]["content"])
            out = json.loads(msgs[2]["content"])
            sf = inp["world_state"]["surface_type"]
            assert "action" in out and "hazard_warning" in out
            if sf != "SAFE_LAND":
                assert out["action"] != "LAND_OK", f"Unsafe LAND_OK generated for {sf}: {out}"
