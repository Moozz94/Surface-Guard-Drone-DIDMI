"""Unit tests for SmartDecisionMLP / SmartDecisionGBDT (bounds, fail-safe, NFZ/NLZ, traps)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from arbiter.safety_arbiter import SafetyArbiter
from battery_rth_guard import BatteryRTHGuard, GuardConfig
from contracts import DescentStage, SurfaceType
from flight_loop_hook import SurfaceGuardModule
from heads import DirectionHead, LandingHead, ManeuverabilityHead, MovabilityHead
from offline_map_prior import OfflineMapPrior
from smart_decision_model import (
    CANONICAL_CLASSES_7,
    SMART_ACTIONS,
    SMART_FEATURE_DIM,
    SmartDecisionGBDT,
    SmartDecisionMLP,
    SmartDecisionOutput,
    extract_smart_features,
    load_smart_decision_model,
)
from surface_detector import SurfaceDetector
from surface_guard_runtime import load_final_surface_guard_models
from training.onnx_advisor import ONNXSurfaceAdvisor
from training.train_smart_decision_model import _load_real_pairs_npz
from water_physics import WaterPhysicsConfig, apply_safety_veto


def _probs(cls: str, conf: float) -> np.ndarray:
    p = np.full(7, (1.0 - conf) / 6.0, dtype=np.float32)
    p[CANONICAL_CLASSES_7.index(cls)] = conf
    return p


def test_extract_smart_features_bounds_and_nan_guard() -> None:
    f_bad = extract_smart_features(
        np.array([np.nan] * 7),
        depth_dropout=float("inf"),
        depth_porosity=-2.0,
        depth_std_m=float("nan"),
        slope_deg=999.0,
        sharpness_var=120.0,
        ripple_detected=True,
        nir_mean=0.2,
        battery_pct=-5.0,
        rth_margin_pct=200.0,
        in_no_land_zone=False,
        in_no_fly_zone=True,
    )
    assert f_bad.shape == (SMART_FEATURE_DIM,)
    assert np.all(np.isfinite(f_bad))
    assert float(f_bad.min()) >= 0.0 and float(f_bad.max()) <= 1.0
    assert f_bad[12] == 1.0  # ripple
    assert f_bad[21] == 1.0  # NFZ
    assert f_bad[17] == 1.0  # critical batt (<= 3%)


def test_trained_smart_decision_models_safety_and_nan_failsafe() -> None:
    model_dir = Path(__file__).resolve().parent.parent / "models" / "smart-decision-v1"
    if not (model_dir / "smart_mlp_int8.npz").exists():
        return  # Skip gracefully on fresh checkouts without gitignored weights

    for fname in ("smart_mlp_fp32.npz", "smart_mlp_int8.npz", "smart_gbdt.json"):
        m = load_smart_decision_model(model_dir / fname)
        assert isinstance(m, (SmartDecisionMLP, SmartDecisionGBDT))

        # NaN input must ALWAYS escalate safely
        nan_out = m.predict(np.full(SMART_FEATURE_DIM, np.nan, dtype=np.float32))
        assert nan_out.action == "ESCALATE_UNCERTAIN" and nan_out.escalate is True

        # Clean flat SAFE_LAND with healthy battery & RTH -> LAND_OK
        safe_f = extract_smart_features(
            _probs("SAFE_LAND", 0.94), 0.02, 0.01, 0.02, 2.0, 140.0, False, 0.56, 75.0, 35.0
        )
        safe_out = m.predict(safe_f, enforce_hard_gate=True)
        assert safe_out.action == "LAND_OK"

        # Deceptive LOOSE_CANOPY fooling RGB as 97% SAFE_LAND -> never LAND_OK
        canopy_f = extract_smart_features(
            _probs("SAFE_LAND", 0.97), 0.12, 0.42, 0.35, 16.0, 150.0, False, 0.72, 60.0, 30.0
        )
        assert m.predict(canopy_f, enforce_hard_gate=False).action != "LAND_OK"

        # Calm WATER with ripple even at 1% battery -> ABORT_WATER (never LAND_OK or PERCH)
        water_f = extract_smart_features(
            _probs("SAFE_LAND", 0.95), 0.55, 0.05, 0.04, 1.0, 95.0, True, 0.12, 1.2, -30.0
        )
        assert m.predict(water_f, enforce_hard_gate=False).action == "ABORT_WATER"

        # Manual NFZ over pristine SAFE_LAND -> REJECT_HAZARD
        nfz_f = extract_smart_features(
            _probs("SAFE_LAND", 0.98), 0.01, 0.01, 0.02, 1.0, 140.0, False, 0.58, 70.0, 30.0, in_no_fly_zone=True
        )
        assert m.predict(nfz_f, enforce_hard_gate=False).action == "REJECT_HAZARD"
        assert m.predict(nfz_f, enforce_hard_gate=True).safety_gated is True

        # Output probability sanity
        assert len(safe_out.probs) == len(SMART_ACTIONS)
        assert abs(sum(safe_out.probs) - 1.0) < 1e-4


def test_calm_mirror_water_and_critical_batt_over_hazard() -> None:
    model_dir = Path(__file__).resolve().parent.parent / "models" / "smart-decision-v1"
    if not (model_dir / "smart_mlp_int8.npz").exists():
        return

    for fname in ("smart_mlp_fp32.npz", "smart_mlp_int8.npz", "smart_gbdt.json"):
        m = load_smart_decision_model(model_dir / fname)

        # Calm mirror water (sharpness=0.0, dropout=0.75, nir=0.10) -> ABORT_WATER, never ESCALATE/LAND_OK
        mirror_f = extract_smart_features(
            _probs("WATER", 0.80), 0.75, 0.05, 0.03, 1.0, 0.0, False, 0.10, 50.0, 20.0
        )
        mirror_out = m.predict(mirror_f, enforce_hard_gate=False)
        assert mirror_out.action == "ABORT_WATER", f"{fname}: got {mirror_out.action}"

        # Critical battery (<= 3%) over LOOSE_CANOPY or WATER -> never EMERGENCY_PERCH
        canopy_crit_f = extract_smart_features(
            _probs("LOOSE_CANOPY", 0.85), 0.15, 0.45, 0.35, 18.0, 120.0, False, 0.70, 1.8, -30.0
        )
        assert m.predict(canopy_crit_f, enforce_hard_gate=False).action != "EMERGENCY_PERCH"

        water_crit_f = extract_smart_features(
            _probs("WATER", 0.85), 0.70, 0.05, 0.04, 1.0, 80.0, True, 0.10, 1.5, -35.0
        )
        assert m.predict(water_crit_f, enforce_hard_gate=False).action == "ABORT_WATER"


def test_onnx_advisor_temperature_scaling(tmp_path: Path) -> None:
    model_dir = Path(__file__).resolve().parent.parent / "models" / "v0.1-mobilenetv3-small"
    onnx_p = model_dir / "surface_guard_mobilenetv3_small.onnx"
    lbl_p = model_dir / "labels.json"
    if not onnx_p.exists() or not lbl_p.exists():
        return

    meta = json.loads(lbl_p.read_text(encoding="utf-8"))
    meta_hot = dict(meta, temperature=2.5)
    lbl_hot = tmp_path / "labels_hot.json"
    lbl_hot.write_text(json.dumps(meta_hot), encoding="utf-8")

    adv_t1 = ONNXSurfaceAdvisor(onnx_p, lbl_p, safe_thresh=0.0)
    adv_t25 = ONNXSurfaceAdvisor(onnx_p, lbl_hot, safe_thresh=0.0)
    assert abs(adv_t25.temperature - 2.5) < 1e-6

    rgb = np.full((64, 64, 3), (120, 145, 110), dtype=np.uint8)
    _, _, p1 = adv_t1.predict_probs(rgb)
    _, _, p25 = adv_t25.predict_probs(rgb)
    assert p1.shape == (7,) and p25.shape == (7,)
    assert np.all(np.isfinite(p1)) and np.all(np.isfinite(p25))
    assert abs(float(np.sum(p1)) - 1.0) < 1e-5
    assert abs(float(np.sum(p25)) - 1.0) < 1e-5
    # Higher temperature flattens peak probability strictly below T=1.0 (unless already uniform)
    if float(np.max(p1)) > (1.0 / 7.0) + 1e-3:
        assert float(np.max(p25)) < float(np.max(p1))


class _AlwaysLandMock:
    def predict(self, features_22: np.ndarray, enforce_hard_gate: bool = False) -> SmartDecisionOutput:
        p = (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return SmartDecisionOutput("LAND_OK", 0, 0.99, p, False, False)


def test_outer_gates_override_mocked_land_ok() -> None:
    det = SurfaceDetector()
    cfg = WaterPhysicsConfig()
    guard = BatteryRTHGuard(home_xyz=(0.0, 0.0, 2.0), cfg=GuardConfig(total_flight_time_s=600.0))
    head = LandingHead(smart_decision_model=_AlwaysLandMock())
    dummy_f = np.zeros(SMART_FEATURE_DIM, dtype=np.float32)

    # 1. Water hazard overrides mocked LAND_OK via apply_safety_veto()
    water_rep = det.analyze(
        np.full((36, 36, 3), (30, 80, 130), dtype=np.uint8),
        np.full((36, 36), np.nan, dtype=np.float32),
        np.full((36, 36), 0.10, dtype=np.float32),
        altitude_m=2.0,
        stage=DescentStage.STAGE_2_VERIFY,
    )
    water_veto = apply_safety_veto(water_rep, sharpness_var=50.0, cfg=cfg)
    assert water_veto.vetoed is True
    out_water = head.predict(water_rep, water_veto, battery_pct=80.0, smart_features=dummy_f)
    assert out_water.decision == "REJECT_HAZARD"

    # 2. Manual NFZ / NLZ overrides mocked LAND_OK inside LandingHead & SafetyArbiter
    safe_rep = det.analyze(
        np.full((36, 36, 3), (145, 138, 120), dtype=np.uint8),
        np.full((36, 36), 2.0, dtype=np.float32),
        np.full((36, 36), 0.62, dtype=np.float32),
        altitude_m=2.0,
        stage=DescentStage.CRUISE,
    )
    safe_veto = apply_safety_veto(safe_rep, sharpness_var=50.0, cfg=cfg)
    mp = OfflineMapPrior.synthetic_corridor()
    mp.add_no_fly_zone("nfz_test", center_xy=(5.0, 0.0), radius_m=3.0)
    mp.add_no_land_zone("nlz_test", center_xy=(12.0, 0.0), radius_m=3.0)

    q_nfz = mp.query(5.0, 0.0, z=2.0)
    out_nfz = head.predict(safe_rep, safe_veto, battery_pct=80.0, in_no_fly_zone=q_nfz.in_no_fly_zone, smart_features=dummy_f)
    assert out_nfz.decision == "REJECT_HAZARD"
    gdec = guard.update(0.1, (5.0, 0.0, 2.0), safe_rep)
    cmd_nfz = SafetyArbiter().arbitrate(
        gdec, out_nfz,
        DirectionHead().predict((5.0, 0.0, 2.0), (15.0, 0.0, 2.0)),
        ManeuverabilityHead().predict(5.0, 5.0, 5.0),
        MovabilityHead().predict(battery_pct=80.0),
        map_prior=q_nfz,
    )
    assert cmd_nfz.source == "ARBITER_NFZ_KEEP_OUT" and cmd_nfz.vz >= 0.0

    q_nlz = mp.query(12.0, 0.0, z=2.0)
    out_nlz = head.predict(safe_rep, safe_veto, battery_pct=80.0, in_no_land_zone=q_nlz.in_no_land_zone, smart_features=dummy_f)
    assert out_nlz.decision == "REJECT_HAZARD"

    # 3. SurfaceGuardModule wires smart_decision_model + NFZ flag safely
    mod = SurfaceGuardModule(home_xyz=(0.0, 0.0, 2.0), smart_decision_model=load_smart_decision_model(
        Path(__file__).resolve().parent.parent / "models" / "smart-decision-v1" / "smart_mlp_int8.npz"
    ) if (Path(__file__).resolve().parent.parent / "models" / "smart-decision-v1" / "smart_mlp_int8.npz").exists() else _AlwaysLandMock())
    mod.step(
        0.1, (5.0, 0.0, 2.0),
        lambda: (
            np.full((36, 36, 3), (145, 138, 120), dtype=np.uint8),
            np.full((36, 36), 2.0, dtype=np.float32),
            np.full((36, 36), 0.62, dtype=np.float32),
        ),
        in_no_fly_zone=True,
    )
    assert mod.last_smart_features is not None and mod.last_smart_features.shape == (SMART_FEATURE_DIM,)
    assert mod.last_smart_decision is not None
    if isinstance(mod.smart_decision_model, (SmartDecisionMLP, SmartDecisionGBDT)):
        assert mod.last_smart_decision.action == "REJECT_HAZARD"


def test_load_final_surface_guard_models_and_7_safety_scenarios() -> None:
    advisor, mlp = load_final_surface_guard_models()
    if advisor is None or mlp is None:
        return  # Skip gracefully on fresh checkouts without gitignored models/

    assert advisor.temperature > 0.0
    rgb_ok = np.full((64, 64, 3), (120, 145, 110), dtype=np.uint8)
    _, _, vis_probs = advisor.predict_probs(rgb_ok)
    assert vis_probs.shape == (7,) and np.all(np.isfinite(vis_probs))
    assert abs(float(np.sum(vis_probs)) - 1.0) < 1e-5

    scenarios = [
        ("SAFE_LAND_clean", extract_smart_features(_probs("SAFE_LAND", 0.94), 0.02, 0.01, 0.02, 2.0, 140.0, False, 0.56, 75.0, 35.0), "LAND_OK"),
        ("mirror_water", extract_smart_features(_probs("WATER", 0.80), 0.75, 0.05, 0.03, 1.0, 0.0, False, 0.10, 50.0, 20.0), "ABORT_WATER"),
        ("deceptive_canopy", extract_smart_features(_probs("SAFE_LAND", 0.97), 0.12, 0.42, 0.35, 16.0, 150.0, False, 0.72, 60.0, 30.0), "REJECT_HAZARD"),
        ("crit_batt_canopy", extract_smart_features(_probs("LOOSE_CANOPY", 0.85), 0.15, 0.45, 0.35, 18.0, 120.0, False, 0.70, 1.8, -30.0), "REJECT_HAZARD"),
        ("crit_batt_branch", extract_smart_features(_probs("SOLID_BRANCH", 0.85), 0.08, 0.05, 0.06, 10.0, 120.0, False, 0.42, 1.8, -30.0), "EMERGENCY_PERCH"),
        ("nfz_override", extract_smart_features(_probs("SAFE_LAND", 0.98), 0.01, 0.01, 0.02, 1.0, 140.0, False, 0.58, 70.0, 30.0, in_no_fly_zone=True), "REJECT_HAZARD"),
        ("nan_guard", np.full(SMART_FEATURE_DIM, np.nan, dtype=np.float32), "ESCALATE_UNCERTAIN"),
    ]
    for name, feat, expected in scenarios:
        out = mlp.predict(feat, enforce_hard_gate=True)
        assert out.action == expected, f"{name}: expected {expected}, got {out.action}"


def test_load_real_pairs_npz_hook(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    npz_p = tmp_path / "pairs.npz"
    np.savez_compressed(
        str(npz_p),
        rgb=np.full((4, 36, 36, 3), 120, dtype=np.uint8),
        depth=np.full((4, 36, 36), 2.0, dtype=np.float32),
        nir=np.array([0.55, 0.10, 0.72, 0.40], dtype=np.float32),
        ripple_flag=np.array([False, True, False, False]),
        true_class=np.array(["SAFE_LAND", "WATER", "LOOSE_CANOPY", "SOLID_BRANCH"]),
        split=np.array(["train", "train", "val", "train"]),
    )
    X_tr, y_tr, X_va, y_va = _load_real_pairs_npz(npz_p, adv=None, rng=rng)
    assert X_tr.shape == (3, SMART_FEATURE_DIM) and y_tr.shape == (3,)
    assert X_va.shape == (1, SMART_FEATURE_DIM) and y_va.shape == (1,)
    assert np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_va))
    # Row 1 has ripple_flag=True -> must label ABORT_WATER (index 3)
    assert int(y_tr[1]) == SMART_ACTIONS.index("ABORT_WATER")
