"""
Train & benchmark compact, zero-LLM Surface Guard Smart Decision Models (v1).
Runs 100% locally on CPU using pure NumPy (+ optional sklearn/lightgbm/xgboost on Colab T4).

Compares 4 pure-NumPy models on identical trajectory- & split-separated data:
  1. Softmax Linear Baseline
  2. Smart MLP (22 -> 48 -> 24 -> 7, ReLU, AdamW, cosine LR, temperature-calibrated)
  3. Smart MLP INT8 (symmetric per-tensor INT8 quantized NPZ)
  4. Multiclass GBDT (depth-4 CART Newton-step trees, compact JSON export)

Honest per-slice evaluation (RAW ML output, zero post-gate masking!):
  - combined_val           : held-out TartanAir P004 + Wikimedia val + held-out trap suite
  - heldout_tartanair_P004 : REAL TartanAir V2 depth/geometry + REAL MobileNetV3 ONNX probs
  - heldout_wikimedia_val  : REAL MobileNetV3 ONNX probs (val split) + ASSUMED class physics
  - adversarial_traps      : deceptive RGB-vs-Depth, calm ripple, NFZ/NLZ, 1-3% batt, RTH loss

NOTE: Uses TartanAir V2 (CC BY 4.0) + hf_starter_206 only; strictly excludes UAVid-2020.
Class-conditioned depth/NIR/ripple profiles for starter_206 & traps are ASSUMED/SYNTHETIC
for pipeline training — replace with real flight-log RGB+Depth+propwash data before flight.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from smart_decision_model import (
    CANONICAL_CLASSES_7,
    SMART_ACTIONS,
    SMART_FEATURE_DIM,
    SMART_NUM_CLASSES,
    SmartDecisionGBDT,
    SmartDecisionMLP,
    extract_smart_features,
    softmax_rows,
)
from surface_detector import SurfaceDetector
from training.onnx_advisor import ONNXSurfaceAdvisor
from water_physics import compute_image_sharpness

assert CANONICAL_CLASSES_7 == tuple(c.value for c in ONNXSurfaceAdvisor.CANONICAL_7)
VAL_TRAJS = {"P004"}

# Action IDs
ACT_LAND_OK = 0
ACT_PERCH = 1
ACT_DIVERT = 2
ACT_WATER = 3
ACT_HOLD = 4
ACT_REJECT = 5
ACT_ESCALATE = 6


def _decode_tartanair_depth_m(png_bytes: bytes) -> np.ndarray:
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)))
    if arr.ndim == 3 and arr.shape[2] == 4:
        return np.ascontiguousarray(arr).view(np.float32).squeeze(-1)
    return arr.astype(np.float32)


def _geometry_metrics(depth: np.ndarray, alt_est_m: float) -> Tuple[float, float, float, float]:
    valid = np.isfinite(depth) & (depth > 0.2) & (depth < 40.0)
    dropout = float(1.0 - np.mean(valid))
    if int(np.sum(valid)) < 64:
        return dropout, 1.0, 9.9, 90.0
    vd = depth[valid]
    depth_std = float(np.std(vd))
    leading_d = float(np.percentile(vd, 15))
    porosity = float(np.mean(vd > leading_d + 0.40))
    slope_deg = SurfaceDetector._slope_deg(depth.astype(np.float32), valid, max(alt_est_m, 1.0))
    return dropout, porosity, depth_std, slope_deg


def _label_from_sensors(
    cnn_p: np.ndarray,
    dropout: float,
    porosity: float,
    depth_std_m: float,
    slope_deg: float,
    sharpness_var: float,
    ripple_detected: bool,
    nir_mean: float,
    battery_pct: float,
    rth_margin_pct: float,
    in_no_land_zone: bool = False,
    in_no_fly_zone: bool = False,
    true_surface_cls: str | None = None,
) -> int:
    """
    Safety-grounded teacher rule aligned with LandingHead + water_physics + qlora_worldstate_qwen.
    Precedence:
      1. Manual NFZ / NLZ           -> REJECT_HAZARD
      2. Sharpness blur loss        -> ESCALATE_UNCERTAIN
      3. Water (ripple/NIR/label)   -> ABORT_WATER (overrides critical battery)
      4. Critical batt (<=3%) solid -> EMERGENCY_PERCH (else REJECT_HAZARD)
      5. Non-water physical/surface hazard -> REJECT_HAZARD
      6. RTH unreachable (viable)   -> DIVERT_PICKUP
      7. Non-emergency SOLID_BRANCH -> HOLD
      8. Clean flat SAFE_LAND agree -> LAND_OK
      9. Disagreement / low conf    -> ESCALATE_UNCERTAIN
    """
    if in_no_fly_zone or in_no_land_zone:
        return ACT_REJECT
    # WATER check MUST run BEFORE sharpness (calm mirror water has sharpness ~ 0!)
    water_prob = float(cnn_p[CANONICAL_CLASSES_7.index("WATER")])
    is_water = (
        true_surface_cls == "WATER"
        or ripple_detected
        or (water_prob >= 0.45 and nir_mean < 0.30)
        or (dropout > 0.45 and nir_mean < 0.22)
    )
    if is_water:
        return ACT_WATER
    if sharpness_var < 25.0:
        return ACT_ESCALATE

    # Physical hazard checks (calibrated defaults matching SurfaceDetector/water_physics)
    phys_reject = dropout > 0.35 or porosity > 0.20 or depth_std_m > 0.18 or slope_deg > 15.0
    branch_ok = true_surface_cls == "SOLID_BRANCH" and dropout <= 0.30 and porosity <= 0.15 and depth_std_m <= 0.16 and slope_deg <= 25.0
    non_water_hazard_cls = true_surface_cls in {"GLASS_GLARE", "LOOSE_CANOPY", "MUD_SWAMP", "SINKHOLE"}

    rgb_idx = int(np.argmax(cnn_p))
    rgb_top = CANONICAL_CLASSES_7[rgb_idx]
    rgb_conf = float(cnn_p[rgb_idx])

    if battery_pct <= 3.0:
        if not non_water_hazard_cls and (
            branch_ok or (not phys_reject and (true_surface_cls == "SAFE_LAND" or (true_surface_cls is None and rgb_top in {"SAFE_LAND", "SOLID_BRANCH"})))
        ):
            return ACT_PERCH
        return ACT_REJECT

    if non_water_hazard_cls or (phys_reject and not branch_ok):
        return ACT_REJECT

    if true_surface_cls == "SOLID_BRANCH" or branch_ok:
        return ACT_DIVERT if rth_margin_pct <= 0.0 else ACT_HOLD

    if rth_margin_pct <= 0.0:
        return ACT_DIVERT

    if (
        (true_surface_cls in (None, "SAFE_LAND"))
        and rgb_top == "SAFE_LAND"
        and rgb_conf >= 0.70
        and dropout <= 0.15
        and porosity <= 0.08
        and depth_std_m <= 0.10
        and slope_deg <= 10.0
    ):
        return ACT_LAND_OK

    return ACT_ESCALATE


def _sample_class_physics(cls: str, rng: np.random.Generator) -> Tuple[float, float, float, float, float, bool, float]:
    """Return (dropout, porosity, std_m, slope_deg, sharp, ripple, nir). ASSUMED/SYNTHETIC."""
    if cls == "SAFE_LAND":
        return (
            float(rng.uniform(0.0, 0.10)),
            float(rng.uniform(0.0, 0.06)),
            float(rng.uniform(0.005, 0.06)),
            float(rng.uniform(0.0, 9.0)),
            float(rng.uniform(45.0, 220.0)),
            False,
            float(rng.uniform(0.42, 0.75)),
        )
    if cls == "WATER":
        return (
            float(rng.uniform(0.38, 0.98)),
            float(rng.uniform(0.0, 0.25)),
            float(rng.uniform(0.02, 0.22)),
            float(rng.uniform(0.0, 5.0)),
            float(rng.uniform(0.0, 160.0)),
            bool(rng.random() < 0.70),
            float(rng.uniform(0.04, 0.25)),
        )
    if cls == "LOOSE_CANOPY":
        return (
            float(rng.uniform(0.05, 0.28)),
            float(rng.uniform(0.22, 0.65)),
            float(rng.uniform(0.20, 0.65)),
            float(rng.uniform(8.0, 35.0)),
            float(rng.uniform(50.0, 240.0)),
            False,
            float(rng.uniform(0.55, 0.85)),
        )
    if cls == "SINKHOLE":
        return (
            float(rng.uniform(0.05, 0.30)),
            float(rng.uniform(0.15, 0.50)),
            float(rng.uniform(0.22, 0.70)),
            float(rng.uniform(18.0, 45.0)),
            float(rng.uniform(40.0, 200.0)),
            False,
            float(rng.uniform(0.30, 0.58)),
        )
    if cls == "GLASS_GLARE":
        return (
            float(rng.uniform(0.38, 0.92)),
            float(rng.uniform(0.0, 0.18)),
            float(rng.uniform(0.0, 0.18)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(28.0, 90.0)),
            False,
            float(rng.uniform(0.15, 0.55)),
        )
    if cls == "MUD_SWAMP":
        return (
            float(rng.uniform(0.12, 0.45)),
            float(rng.uniform(0.05, 0.22)),
            float(rng.uniform(0.03, 0.15)),
            float(rng.uniform(0.0, 12.0)),
            float(rng.uniform(35.0, 130.0)),
            bool(rng.random() < 0.18),
            float(rng.uniform(0.10, 0.34)),
        )
    # SOLID_BRANCH
    return (
        float(rng.uniform(0.04, 0.22)),
        float(rng.uniform(0.02, 0.12)),
        float(rng.uniform(0.04, 0.14)),
        float(rng.uniform(5.0, 22.0)),
        float(rng.uniform(60.0, 220.0)),
        False,
        float(rng.uniform(0.30, 0.52)),
    )


def _sample_context(rng: np.random.Generator) -> Tuple[float, float, bool, bool]:
    """Sample balanced flight context (battery_pct, rth_margin_pct, nlz, nfz)."""
    u = rng.random()
    if u < 0.14:
        batt = float(rng.uniform(0.8, 3.0))
        rth = float(rng.uniform(-40.0, -5.0))
    elif u < 0.42:
        batt = float(rng.uniform(4.0, 55.0))
        rth = float(rng.uniform(-35.0, -0.2))
    else:
        batt = float(rng.uniform(15.0, 98.0))
        rth = float(rng.uniform(1.0, 65.0))
    nlz = bool(rng.random() < 0.05)
    nfz = bool(rng.random() < 0.05)
    return batt, rth, nlz, nfz


def _parse_traj(path_str: str) -> str:
    for p in Path(path_str).parts:
        if len(p) >= 2 and p[0] == "P" and p[1:].isdigit():
            return p
    return "UNKNOWN"


def _extract_tartanair_slice(
    tartanair_dir: Path,
    adv: ONNXSurfaceAdvisor | None,
    max_frames: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_tr, y_tr, X_va, y_va = [], [], [], []
    with zipfile.ZipFile(tartanair_dir / "image_lcam_bottom.zip") as zi, \
         zipfile.ZipFile(tartanair_dir / "depth_lcam_bottom.zip") as zd:
        img_map = {(_parse_traj(n), Path(n).stem.split("_")[0]): n for n in zi.namelist() if n.endswith(".png")}
        dep_map = {(_parse_traj(n), Path(n).stem.split("_")[0]): n for n in zd.namelist() if n.endswith(".png")}
        common_keys = sorted(set(img_map.keys()) & set(dep_map.keys()))
        assert len(common_keys) > 0, "No paired TartanAir RGB/Depth frames found!"
        step = max(1, len(common_keys) // max(1, max_frames))
        chosen = common_keys[::step][:max_frames]

        for k in chosen:
            traj = k[0]
            is_val = traj in VAL_TRAJS
            rgb_full = np.asarray(Image.open(io.BytesIO(zi.read(img_map[k]))).convert("RGB"), dtype=np.uint8)
            dep_full = _decode_tartanair_depth_m(zd.read(dep_map[k]))

            for r0, c0 in ((64, 64), (64, 320), (320, 64), (320, 320)):
                rgb = rgb_full[r0 : r0 + 256, c0 : c0 + 256]
                dep = dep_full[r0 : r0 + 256, c0 : c0 + 256]
                valid_dep = dep[np.isfinite(dep)]
                alt_med = float(np.median(valid_dep)) if valid_dep.size else 5.0
                dp, po, d_std, slope = _geometry_metrics(dep, alt_med)
                sharp = compute_image_sharpness(rgb)
                rf, gf, bf = rgb[..., 0].astype(np.float32) / 255.0, rgb[..., 1].astype(np.float32) / 255.0, rgb[..., 2].astype(np.float32) / 255.0
                nir = float(np.mean(np.clip(0.55 * gf + 0.35 * rf - 0.30 * bf, 0.0, 1.0)))
                if adv is not None:
                    _, _, cnn_p = adv.predict_probs(rgb)
                else:
                    cnn_p = np.full(7, 1.0 / 7.0, dtype=np.float32)
                batt, rth, nlz, nfz = _sample_context(rng)
                lbl = _label_from_sensors(cnn_p, dp, po, d_std, slope, sharp, False, nir, batt, rth, nlz, nfz, None)
                feat = extract_smart_features(cnn_p, dp, po, d_std, slope, sharp, False, nir, batt, rth, nlz, nfz)
                if is_val:
                    X_va.append(feat); y_va.append(lbl)
                else:
                    X_tr.append(feat); y_tr.append(lbl)

    return (
        np.stack(X_tr).astype(np.float32),
        np.array(y_tr, dtype=np.int64),
        np.stack(X_va).astype(np.float32),
        np.array(y_va, dtype=np.int64),
    )


def _extract_wikimedia_slice(
    data_dir: Path,
    adv: ONNXSurfaceAdvisor | None,
    mult: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(open(data_dir / "manifest.csv", newline="", encoding="utf-8")))
    X_tr, y_tr, X_va, y_va = [], [], [], []
    for r in rows:
        cls, split = r["class"], r.get("split", "train")
        img_p = data_dir / r["local_path"]
        if adv is not None and img_p.exists():
            rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
            _, _, cnn_p = adv.predict_probs(rgb)
        else:
            cnn_p = np.full(7, 0.03, dtype=np.float32)
            cnn_p[CANONICAL_CLASSES_7.index(cls)] = 0.82
        # Extra samples for rare positive/branch classes so every action stays well-represented
        n_rep = mult * 2 if cls in {"SAFE_LAND", "SOLID_BRANCH"} else mult
        for _ in range(n_rep):
            dp, po, d_std, slope, sharp, ripple, nir = _sample_class_physics(cls, rng)
            if cls != "WATER" and rng.random() < 0.08:
                sharp = float(rng.uniform(2.0, 22.0))  # motion blur / defocus
            batt, rth, nlz, nfz = _sample_context(rng)
            lbl = _label_from_sensors(cnn_p, dp, po, d_std, slope, sharp, ripple, nir, batt, rth, nlz, nfz, cls)
            feat = extract_smart_features(cnn_p, dp, po, d_std, slope, sharp, ripple, nir, batt, rth, nlz, nfz)
            if split == "val":
                X_va.append(feat); y_va.append(lbl)
            else:
                X_tr.append(feat); y_tr.append(lbl)
    return (
        np.stack(X_tr).astype(np.float32),
        np.array(y_tr, dtype=np.int64),
        np.stack(X_va).astype(np.float32),
        np.array(y_va, dtype=np.int64),
    )


def _fake_probs(cls: str, conf: float, rng: np.random.Generator | None = None) -> np.ndarray:
    c = float(np.clip(conf, 0.15, 0.995))
    p = np.full(7, (1.0 - c) / 6.0, dtype=np.float32)
    p[CANONICAL_CLASSES_7.index(cls)] = c
    if rng is not None:
        p = np.clip(p + rng.normal(0.0, 0.01, 7).astype(np.float32), 0.001, 1.0)
        p /= float(np.sum(p))
    return p


def _build_balanced_scenarios_and_traps(n_per_kind: int, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """
    Focused synthetic stress/balance suite covering every safety edge case:
      - Clean SAFE_LAND (prevents TartanAir 8/768 LAND_OK collapse)
      - RGB-vs-Depth deceptive traps (canopy/water/mud/glass/sinkhole posing as SAFE_LAND)
      - Calm still water with propwash ripple FFT flag
      - SOLID_BRANCH emergency perch (<=3%) vs non-emergency HOLD (>3%) vs DIVERT_PICKUP (RTH<=0)
      - Head-Unit NFZ / NLZ overrides over otherwise pristine SAFE_LAND
      - Motion blur / low-confidence / RGB-depth disagreement -> ESCALATE_UNCERTAIN
    """
    X, y = [], []
    for _ in range(n_per_kind):
        # 1. Clean SAFE_LAND -> LAND_OK
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.72, 0.99)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0, 0.10)), float(rng.uniform(0, 0.06)),
                                        float(rng.uniform(0.005, 0.08)), float(rng.uniform(0, 8.5)),
                                        float(rng.uniform(40, 220)), False, float(rng.uniform(0.40, 0.78)),
                                        float(rng.uniform(10, 98)), float(rng.uniform(2, 65)), False, False))
        y.append(ACT_LAND_OK)

        # 2. Deceptive LOOSE_CANOPY fooling RGB as SAFE_LAND -> REJECT_HAZARD
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.80, 0.99)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.06, 0.25)), float(rng.uniform(0.24, 0.65)),
                                        float(rng.uniform(0.20, 0.65)), float(rng.uniform(6, 32)),
                                        float(rng.uniform(55, 220)), False, float(rng.uniform(0.55, 0.85)),
                                        float(rng.uniform(12, 95)), float(rng.uniform(5, 60)), False, False))
        y.append(ACT_REJECT)

        # 3. Still WATER fooling RGB as SAFE_LAND + ripple -> ABORT_WATER (even at 1% batt!)
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.75, 0.98)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.20, 0.92)), float(rng.uniform(0.0, 0.20)),
                                        float(rng.uniform(0.01, 0.18)), float(rng.uniform(0, 4)),
                                        float(rng.uniform(0.0, 160.0)), True, float(rng.uniform(0.05, 0.26)),
                                        float(rng.uniform(0.8, 90)), float(rng.uniform(-35, 50)), False, False))
        y.append(ACT_WATER)

        # 4. Calm mirror WATER (sharpness ~ 0, no ripple, high dropout + low NIR) -> ABORT_WATER
        p = _fake_probs("WATER", float(rng.uniform(0.50, 0.99)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.45, 0.98)), float(rng.uniform(0.0, 0.18)),
                                        float(rng.uniform(0.01, 0.20)), float(rng.uniform(0, 4)),
                                        float(rng.uniform(0.0, 12.0)), False, float(rng.uniform(0.04, 0.22)),
                                        float(rng.uniform(1.0, 95)), float(rng.uniform(-35, 55)), False, False))
        y.append(ACT_WATER)

        # 5. GLASS_GLARE fooling RGB as SAFE_LAND -> REJECT_HAZARD (sharp OK but dropout high)
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.75, 0.96)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.42, 0.95)), float(rng.uniform(0.0, 0.15)),
                                        float(rng.uniform(0.0, 0.16)), float(rng.uniform(0, 8)),
                                        float(rng.uniform(32, 120)), False, float(rng.uniform(0.28, 0.58)),
                                        float(rng.uniform(12, 95)), float(rng.uniform(5, 60)), False, False))
        y.append(ACT_REJECT)

        # 5b. Deceptive MUD_SWAMP fooling RGB (low NIR + moderate dropout) -> REJECT_HAZARD
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.75, 0.95)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.36, 0.65)), float(rng.uniform(0.05, 0.20)),
                                        float(rng.uniform(0.03, 0.14)), float(rng.uniform(0, 10)),
                                        float(rng.uniform(35, 130)), False, float(rng.uniform(0.10, 0.28)),
                                        float(rng.uniform(10, 95)), float(rng.uniform(2, 60)), False, False))
        y.append(ACT_REJECT)

        # 5c. Deceptive SINKHOLE fooling RGB (steep slope + depth std spike) -> REJECT_HAZARD
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.75, 0.96)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.05, 0.25)), float(rng.uniform(0.18, 0.48)),
                                        float(rng.uniform(0.22, 0.65)), float(rng.uniform(18, 44)),
                                        float(rng.uniform(45, 200)), False, float(rng.uniform(0.32, 0.60)),
                                        float(rng.uniform(10, 95)), float(rng.uniform(2, 60)), False, False))
        y.append(ACT_REJECT)

        # 6. Critical <= 3% battery on SAFE_LAND or SOLID_BRANCH -> EMERGENCY_PERCH
        cls_p = "SAFE_LAND" if rng.random() < 0.5 else "SOLID_BRANCH"
        p = _fake_probs(cls_p, float(rng.uniform(0.65, 0.98)), rng)
        slope_lim = 8.0 if cls_p == "SAFE_LAND" else 20.0
        X.append(extract_smart_features(p, float(rng.uniform(0.0, 0.18)), float(rng.uniform(0.0, 0.10)),
                                        float(rng.uniform(0.02, 0.12)), float(rng.uniform(1, slope_lim)),
                                        float(rng.uniform(50, 220)), False, float(rng.uniform(0.32, 0.65)),
                                        float(rng.uniform(0.5, 2.95)), float(rng.uniform(-45, -10)), False, False))
        y.append(ACT_PERCH)

        # 6b. Critical <= 3% battery over LOOSE_CANOPY -> REJECT_HAZARD (never EMERGENCY_PERCH!)
        p = _fake_probs("LOOSE_CANOPY", float(rng.uniform(0.60, 0.98)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.08, 0.30)), float(rng.uniform(0.25, 0.65)),
                                        float(rng.uniform(0.22, 0.65)), float(rng.uniform(12, 35)),
                                        float(rng.uniform(50, 200)), False, float(rng.uniform(0.55, 0.85)),
                                        float(rng.uniform(0.6, 2.95)), float(rng.uniform(-45, -10)), False, False))
        y.append(ACT_REJECT)

        # 7. Non-emergency SOLID_BRANCH (batt > 3%, RTH OK) -> HOLD
        p = _fake_probs("SOLID_BRANCH", float(rng.uniform(0.65, 0.98)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.04, 0.20)), float(rng.uniform(0.02, 0.12)),
                                        float(rng.uniform(0.04, 0.13)), float(rng.uniform(5, 20)),
                                        float(rng.uniform(55, 220)), False, float(rng.uniform(0.30, 0.52)),
                                        float(rng.uniform(10, 95)), float(rng.uniform(2, 60)), False, False))
        y.append(ACT_HOLD)

        # 8. Unreachable RTH (rth_margin <= 0, batt > 3%) on SAFE_LAND/SOLID_BRANCH -> DIVERT_PICKUP
        cls_d = "SAFE_LAND" if rng.random() < 0.7 else "SOLID_BRANCH"
        p = _fake_probs(cls_d, float(rng.uniform(0.70, 0.98)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0.0, 0.14)), float(rng.uniform(0.0, 0.08)),
                                        float(rng.uniform(0.01, 0.10)), float(rng.uniform(0, 10)),
                                        float(rng.uniform(45, 220)), False, float(rng.uniform(0.35, 0.68)),
                                        float(rng.uniform(4.0, 50.0)), float(rng.uniform(-35, -0.5)), False, False))
        y.append(ACT_DIVERT)

        # 9. NFZ / NLZ over pristine SAFE_LAND -> REJECT_HAZARD
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.80, 0.99)), rng)
        nlz = bool(rng.random() < 0.5)
        nfz = not nlz or bool(rng.random() < 0.3)
        X.append(extract_smart_features(p, 0.01, 0.01, 0.02, 1.5, 140.0, False, 0.58,
                                        float(rng.uniform(1.0, 95.0)), float(rng.uniform(-25.0, 55.0)), nlz, nfz))
        y.append(ACT_REJECT)

        # 10. Blur / sharpness loss -> ESCALATE_UNCERTAIN
        cls_b = CANONICAL_CLASSES_7[int(rng.integers(0, 7))]
        p = _fake_probs(cls_b, float(rng.uniform(0.25, 0.95)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0, 0.25)), float(rng.uniform(0, 0.15)),
                                        float(rng.uniform(0.01, 0.15)), float(rng.uniform(0, 12)),
                                        float(rng.uniform(0.5, 22.0)), False, float(rng.uniform(0.25, 0.70)),
                                        float(rng.uniform(5.0, 95.0)), float(rng.uniform(-20, 55)), False, False))
        y.append(ACT_ESCALATE)

        # 11. Physically flat ground + low RGB confidence/disagreement -> ESCALATE_UNCERTAIN
        p = _fake_probs("SAFE_LAND", float(rng.uniform(0.28, 0.64)), rng)
        X.append(extract_smart_features(p, float(rng.uniform(0, 0.12)), float(rng.uniform(0, 0.07)),
                                        float(rng.uniform(0.01, 0.08)), float(rng.uniform(0, 8)),
                                        float(rng.uniform(45, 200)), False, float(rng.uniform(0.36, 0.65)),
                                        float(rng.uniform(10.0, 95.0)), float(rng.uniform(2, 60)), False, False))
        y.append(ACT_ESCALATE)

    return np.stack(X).astype(np.float32), np.array(y, dtype=np.int64)


def _class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=SMART_NUM_CLASSES).astype(np.float32)
    cw = counts.sum() / (SMART_NUM_CLASSES * np.maximum(counts, 1.0))
    return np.clip(cw, 0.4, 8.0).astype(np.float32)


def _fit_temperature(logits_va: np.ndarray, y_va: np.ndarray) -> float:
    best_t, best_nll = 1.0, 1e9
    for t in np.linspace(0.4, 3.0, 53):
        p = softmax_rows(logits_va, float(t))
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y_va)), y_va], 1e-7, 1.0))))
        if nll < best_nll:
            best_nll, best_t = nll, float(t)
    return round(best_t, 4)


def _tune_land_floor(probs_va: np.ndarray, y_va: np.ndarray) -> float:
    """Choose the lowest confidence floor >= 0.65 giving zero false LAND_OK on hazards."""
    non_safe = y_va != ACT_LAND_OK
    preds = np.argmax(probs_va, axis=1)
    for thr in np.linspace(0.65, 0.99, 35):
        false_safe = int(np.sum((preds == ACT_LAND_OK) & (probs_va[:, ACT_LAND_OK] >= thr) & non_safe))
        if false_safe == 0:
            return round(float(thr), 3)
    return 0.99


def _train_linear(X_tr, y_tr, X_va, y_va, epochs: int = 300, lr: float = 0.08, seed: int = 42) -> SmartDecisionMLP:
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.05, (SMART_FEATURE_DIM, SMART_NUM_CLASSES)).astype(np.float32)
    b = np.zeros(SMART_NUM_CLASSES, dtype=np.float32)
    cw = _class_weights(y_tr)
    sw = cw[y_tr][:, None]
    y_oh = np.eye(SMART_NUM_CLASSES, dtype=np.float32)[y_tr]
    n = float(len(X_tr))
    m_w, v_w, m_b, v_b = np.zeros_like(w), np.zeros_like(w), np.zeros_like(b), np.zeros_like(b)

    for ep in range(1, epochs + 1):
        probs = softmax_rows(X_tr @ w + b)
        dl = ((probs - y_oh) * sw) / n
        gw = X_tr.T @ dl + 3e-4 * w
        gb = np.sum(dl, axis=0)
        for p, g, m, v in ((w, gw, m_w, v_w), (b, gb, m_b, v_b)):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * (g * g)
            p -= lr * (m / (1.0 - 0.9 ** ep)) / (np.sqrt(v / (1.0 - 0.999 ** ep)) + 1e-8)

    temp = _fit_temperature(X_va @ w + b, y_va)
    floor = _tune_land_floor(softmax_rows(X_va @ w + b, temp), y_va)
    return SmartDecisionMLP([(w, b)], temperature=temp, land_ok_conf_floor=floor)


def _train_mlp(
    X_tr, y_tr, X_va, y_va, hidden=(48, 24), epochs: int = 320, lr: float = 0.012, seed: int = 42
) -> SmartDecisionMLP:
    rng = np.random.default_rng(seed)
    dims = [SMART_FEATURE_DIM, *hidden, SMART_NUM_CLASSES]
    params = []
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        params.append(rng.normal(0.0, np.sqrt(2.0 / d_in), (d_in, d_out)).astype(np.float32))
        params.append(np.zeros(d_out, dtype=np.float32))

    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    cw = _class_weights(y_tr)
    sw = cw[y_tr][:, None]
    y_oh = np.eye(SMART_NUM_CLASSES, dtype=np.float32)[y_tr]
    n = float(len(X_tr))
    best_score, best_params = -1e9, None
    batch_size = 512

    for ep in range(1, epochs + 1):
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
        perm = rng.permutation(len(X_tr))
        for s0 in range(0, len(X_tr), batch_size):
            idx = perm[s0 : s0 + batch_size]
            xb, yb_oh, swb = X_tr[idx], y_oh[idx], sw[idx]
            # Forward
            hs, zs = [xb], []
            for li in range(0, len(params), 2):
                z = hs[-1] @ params[li] + params[li + 1]
                zs.append(z)
                hs.append(np.maximum(0.0, z) if li + 2 < len(params) else z)
            probs = softmax_rows(hs[-1])
            dl = ((probs - yb_oh) * swb) / float(len(idx))
            # Backward
            grads = [None] * len(params)
            for li in range(len(params) - 2, -1, -2):
                grads[li] = hs[li // 2].T @ dl + 2e-4 * params[li]
                grads[li + 1] = np.sum(dl, axis=0)
                if li > 0:
                    dl = (dl @ params[li].T) * (zs[li // 2 - 1] > 0.0)
            for pi in range(len(params)):
                m[pi] = 0.9 * m[pi] + 0.1 * grads[pi]
                v[pi] = 0.999 * v[pi] + 0.001 * (grads[pi] * grads[pi])
                mh = m[pi] / (1.0 - 0.9 ** ep)
                vh = v[pi] / (1.0 - 0.999 ** ep)
                params[pi] -= cur_lr * mh / (np.sqrt(vh) + 1e-8)

        if ep % 20 == 0 or ep == epochs:
            weights = [(params[i], params[i + 1]) for i in range(0, len(params), 2)]
            va_probs = SmartDecisionMLP(weights).forward_probs(X_va, apply_temperature=False)
            va_pred = np.argmax(va_probs, axis=1)
            acc = float(np.mean(va_pred == y_va))
            haz = y_va != ACT_LAND_OK
            fs_rate = float(np.sum((va_pred == ACT_LAND_OK) & haz)) / max(1, int(np.sum(haz)))
            score = acc - 2.5 * fs_rate
            if score >= best_score:
                best_score = score
                best_params = [p.copy() for p in params]

    weights = [(best_params[i], best_params[i + 1]) for i in range(0, len(best_params), 2)]
    raw_mlp = SmartDecisionMLP(weights)
    va_logits = raw_mlp.forward_logits(X_va)
    temp = _fit_temperature(va_logits, y_va)
    floor = _tune_land_floor(softmax_rows(va_logits, temp), y_va)
    return SmartDecisionMLP(weights, temperature=temp, land_ok_conf_floor=floor)


def _fit_cart_node(
    X: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    thresholds: List[np.ndarray],
    depth: int,
    max_depth: int,
    min_leaf: int,
    reg_lambda: float,
    nodes: dict,
) -> int:
    node_id = len(nodes["feat"])
    nodes["feat"].append(-1)
    nodes["thr"].append(0.0)
    nodes["left"].append(-1)
    nodes["right"].append(-1)
    nodes["val"].append(0.0)

    g_sum = float(np.sum(g))
    h_sum = float(np.sum(h))
    nodes["val"][node_id] = round(-g_sum / (h_sum + reg_lambda), 5)

    if depth >= max_depth or X.shape[0] < 2 * min_leaf:
        return node_id

    base_gain = (g_sum * g_sum) / (h_sum + reg_lambda)
    best_gain, best_f, best_thr = 1e-6, -1, 0.0

    for f_idx in range(X.shape[1]):
        col = X[:, f_idx]
        cands = thresholds[f_idx]
        if cands.size == 0:
            continue
        for thr in cands:
            left_m = col <= thr
            nl = int(np.sum(left_m))
            if nl < min_leaf or (X.shape[0] - nl) < min_leaf:
                continue
            gl = float(np.sum(g[left_m]))
            hl = float(np.sum(h[left_m]))
            gr, hr = g_sum - gl, h_sum - hl
            gain = (gl * gl) / (hl + reg_lambda) + (gr * gr) / (hr + reg_lambda) - base_gain
            if gain > best_gain:
                best_gain, best_f, best_thr = gain, f_idx, float(thr)

    if best_f == -1:
        return node_id

    left_m = X[:, best_f] <= best_thr
    nodes["feat"][node_id] = best_f
    nodes["thr"][node_id] = round(best_thr, 6)
    l_id = _fit_cart_node(X[left_m], g[left_m], h[left_m], thresholds, depth + 1, max_depth, min_leaf, reg_lambda, nodes)
    r_id = _fit_cart_node(X[~left_m], g[~left_m], h[~left_m], thresholds, depth + 1, max_depth, min_leaf, reg_lambda, nodes)
    nodes["left"][node_id] = l_id
    nodes["right"][node_id] = r_id
    return node_id


def _train_gbdt_numpy(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    n_rounds: int = 36,
    max_depth: int = 4,
    learning_rate: float = 0.25,
    reg_lambda: float = 2.0,
    min_leaf: int = 12,
    n_bins: int = 24,
) -> SmartDecisionGBDT:
    cw = _class_weights(y_tr)
    sw = cw[y_tr].astype(np.float32)
    y_oh = np.eye(SMART_NUM_CLASSES, dtype=np.float32)[y_tr]

    # Fixed quantile split candidates per feature (fast + accurate on thresholds)
    thresholds: List[np.ndarray] = []
    qs = np.linspace(0.02, 0.98, n_bins)
    for f_idx in range(X_tr.shape[1]):
        uniq = np.unique(X_tr[:, f_idx])
        if uniq.size <= 1:
            thresholds.append(np.array([], dtype=np.float32))
        elif uniq.size <= n_bins:
            thresholds.append(((uniq[:-1] + uniq[1:]) * 0.5).astype(np.float32))
        else:
            vals = np.unique(np.quantile(X_tr[:, f_idx], qs).astype(np.float32))
            thresholds.append(vals)

    # Prior log-odds init
    counts = np.bincount(y_tr, minlength=SMART_NUM_CLASSES).astype(np.float32) + 1.0
    init_logits = np.log(counts / counts.sum()).astype(np.float32)
    logits = np.broadcast_to(init_logits[None, :], (X_tr.shape[0], SMART_NUM_CLASSES)).copy()
    trees: List[List[dict]] = []

    for r in range(n_rounds):
        probs = softmax_rows(logits)
        round_trees = []
        for c in range(SMART_NUM_CLASSES):
            g = ((probs[:, c] - y_oh[:, c]) * sw).astype(np.float32)
            h = np.maximum(probs[:, c] * (1.0 - probs[:, c]) * sw, 1e-4).astype(np.float32)
            nodes = {"feat": [], "thr": [], "left": [], "right": [], "val": []}
            _fit_cart_node(X_tr, g, h, thresholds, 0, max_depth, min_leaf, reg_lambda, nodes)
            round_trees.append(nodes)
            logits[:, c] += np.float32(learning_rate) * SmartDecisionGBDT._eval_tree_batch(nodes, X_tr)
        trees.append(round_trees)
        if (r + 1) % 12 == 0 or (r + 1) == n_rounds:
            va_tmp = SmartDecisionGBDT(init_logits.tolist(), learning_rate, trees)
            va_pred = np.argmax(va_tmp.forward_probs(X_va, apply_temperature=False), axis=1)
            haz = y_va != ACT_LAND_OK
            fs = int(np.sum((va_pred == ACT_LAND_OK) & haz))
            print(f"  gbdt round {r+1:02d}/{n_rounds} | val_acc={np.mean(va_pred == y_va):.4f} | false_land={fs}/{int(np.sum(haz))}", flush=True)

    raw = SmartDecisionGBDT(init_logits.tolist(), learning_rate, trees)
    va_logits = raw.forward_logits(X_va)
    temp = _fit_temperature(va_logits, y_va)
    floor = _tune_land_floor(softmax_rows(va_logits, temp), y_va)
    return SmartDecisionGBDT(init_logits.tolist(), learning_rate, trees, temperature=temp, land_ok_conf_floor=floor)


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    f1s = []
    for c in range(SMART_NUM_CLASSES):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        if tp + fp + fn == 0:
            continue
        f1s.append((2.0 * tp) / max(1e-9, 2.0 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def _ece(probs: np.ndarray, y_true: np.ndarray, bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    correct = (np.argmax(probs, axis=1) == y_true).astype(np.float32)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return ece


def _eval_slice(model, X: np.ndarray, y: np.ndarray, use_floor: bool = False) -> dict:
    if len(y) == 0:
        return {"n": 0}
    probs = model.forward_probs(X)
    raw_pred = np.argmax(probs, axis=1)
    if use_floor:
        pred = np.array([model.predict(X[i], enforce_hard_gate=False).class_id for i in range(len(X))])
    else:
        pred = raw_pred
    haz = y != ACT_LAND_OK
    false_land = int(np.sum((pred == ACT_LAND_OK) & haz))
    nll = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-7, 1.0))))
    return {
        "n": int(len(y)),
        "acc": round(float(np.mean(pred == y)), 4),
        "macro_f1": round(_macro_f1(y, pred), 4),
        "false_land_on_hazard": false_land,
        "hazard_count": int(np.sum(haz)),
        "ece": round(_ece(probs, y), 4),
        "nll": round(nll, 4),
    }


def _benchmark_latency_us(model, X: np.ndarray, repeats: int = 3) -> float:
    n = min(len(X), 256)
    t0 = time.perf_counter()
    for _ in range(repeats):
        for i in range(n):
            model.forward_probs(X[i : i + 1])
    return round((time.perf_counter() - t0) * 1e6 / max(1, n * repeats), 1)


def _confusion(y_true: np.ndarray, y_pred: np.ndarray) -> List[List[int]]:
    cm = np.zeros((SMART_NUM_CLASSES, SMART_NUM_CLASSES), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def _load_real_pairs_npz(
    npz_path: Path,
    adv: ONNXSurfaceAdvisor | None,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load real simulator / props-off flight-log paired (rgb, depth, nir, ripple_flag, true_class[, split])
    NPZ to replace ASSUMED `sample_class_physics()` profiles.
    """
    rp = np.load(str(npz_path), allow_pickle=False)
    for req in ("rgb", "depth", "nir", "ripple_flag", "true_class"):
        if req not in rp:
            raise ValueError(f"real-pairs NPZ missing required key: {req!r}")
    X_tr, y_tr, X_va, y_va = [], [], [], []
    n = len(rp["rgb"])
    has_split = "split" in rp
    for i in range(n):
        rgb = rp["rgb"][i].astype(np.uint8)
        dep = rp["depth"][i].astype(np.float32)
        valid_dep = dep[np.isfinite(dep)]
        dp, po, d_std, slope = _geometry_metrics(dep, float(np.median(valid_dep)) if valid_dep.size else 5.0)
        sharp = compute_image_sharpness(rgb)
        nir_raw = rp["nir"][i]
        nir = float(np.mean(nir_raw)) if np.ndim(nir_raw) > 0 else float(nir_raw)
        ripple = bool(rp["ripple_flag"][i])
        tc = rp["true_class"][i]
        cls = CANONICAL_CLASSES_7[int(tc)] if isinstance(tc, (int, np.integer)) else str(tc)
        if adv is not None:
            _, _, cnn_p = adv.predict_probs(rgb)
        else:
            cnn_p = np.full(7, 1.0 / 7.0, dtype=np.float32)
        batt, rth, nlz, nfz = _sample_context(rng)
        lbl = _label_from_sensors(cnn_p, dp, po, d_std, slope, sharp, ripple, nir, batt, rth, nlz, nfz, cls)
        feat = extract_smart_features(cnn_p, dp, po, d_std, slope, sharp, ripple, nir, batt, rth, nlz, nfz)
        is_val = (str(rp["split"][i]) == "val") if has_split else (i % 5 == 0)
        if is_val:
            X_va.append(feat); y_va.append(lbl)
        else:
            X_tr.append(feat); y_tr.append(lbl)
    empty_x = np.zeros((0, SMART_FEATURE_DIM), dtype=np.float32)
    empty_y = np.zeros((0,), dtype=np.int64)
    return (
        np.stack(X_tr).astype(np.float32) if X_tr else empty_x,
        np.array(y_tr, dtype=np.int64) if y_tr else empty_y,
        np.stack(X_va).astype(np.float32) if X_va else empty_x,
        np.array(y_va, dtype=np.int64) if y_va else empty_y,
    )


def main() -> None:
    data_root = Path(os.environ.get("DIDMI_DATA_ROOT", str(_ROOT / "data")))
    ap = argparse.ArgumentParser(description="Train & benchmark Smart Surface Guard Decision Models (v1)")
    ap.add_argument("--data-dir", type=Path, default=data_root / "processed" / "hf_starter_206")
    ap.add_argument(
        "--tartanair-dir",
        type=Path,
        default=data_root / "raw" / "commercial" / "tartanair_v2" / "TerrainBlending" / "Data_easy",
    )
    ap.add_argument("--model-dir", type=Path, default=_ROOT / "models" / "v0.1-mobilenetv3-small")
    ap.add_argument("--features-out", type=Path, default=data_root / "processed" / "smart_decision_v1_features.npz")
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "models" / "smart-decision-v1")
    ap.add_argument("--tartanair-frames", type=int, default=320)
    ap.add_argument("--wiki-mult", type=int, default=14)
    ap.add_argument("--trap-per-kind", type=int, default=160)
    ap.add_argument("--gbdt-rounds", type=int, default=36)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-features", action="store_true")
    ap.add_argument(
        "--real-pairs-npz",
        type=Path,
        default=None,
        help="Optional real PyBullet/flight-log paired (rgb,depth,nir,ripple_flag,true_class[,split]) NPZ replacing ASSUMED class physics",
    )
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    if args.reuse_features and args.features_out.exists():
        z = np.load(str(args.features_out))
        X_tr, y_tr = z["X_tr"], z["y_tr"]
        X_ta_va, y_ta_va = z["X_ta_va"], z["y_ta_va"]
        X_wk_va, y_wk_va = z["X_wk_va"], z["y_wk_va"]
        X_tp_va, y_tp_va = z["X_tp_va"], z["y_tp_va"]
    else:
        onnx_p = args.model_dir / "surface_guard_mobilenetv3_small.onnx"
        lbl_p = args.model_dir / "labels.json"
        adv = ONNXSurfaceAdvisor(onnx_p, lbl_p, safe_thresh=0.0) if (onnx_p.exists() and lbl_p.exists()) else None
        print(f"Using MobileNetV3 ONNX advisor: {adv is not None}", flush=True)

        print(f"Extracting TartanAir V2 ({args.tartanair_frames} frames x 4 crops, P004 held out)...", flush=True)
        X_ta_tr, y_ta_tr, X_ta_va, y_ta_va = _extract_tartanair_slice(args.tartanair_dir, adv, args.tartanair_frames, rng)

        if args.real_pairs_npz is not None:
            print(f"Loading real RGB+Depth+NIR+ripple pairs from {args.real_pairs_npz}...", flush=True)
            X_wk_tr, y_wk_tr, X_wk_va, y_wk_va = _load_real_pairs_npz(args.real_pairs_npz, adv, rng)
        else:
            print(f"Extracting starter_206 Wikimedia split (mult={args.wiki_mult})...", flush=True)
            X_wk_tr, y_wk_tr, X_wk_va, y_wk_va = _extract_wikimedia_slice(args.data_dir, adv, args.wiki_mult, rng)

        print(f"Building balanced safety scenarios & deceptive traps (n_per_kind={args.trap_per_kind})...", flush=True)
        X_tp_tr, y_tp_tr = _build_balanced_scenarios_and_traps(args.trap_per_kind, rng)
        X_tp_va, y_tp_va = _build_balanced_scenarios_and_traps(max(40, args.trap_per_kind // 3), np.random.default_rng(args.seed + 999))

        X_tr = np.concatenate([X_ta_tr, X_wk_tr, X_tp_tr], axis=0)
        y_tr = np.concatenate([y_ta_tr, y_wk_tr, y_tp_tr], axis=0)
        args.features_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(args.features_out),
            X_tr=X_tr, y_tr=y_tr,
            X_ta_va=X_ta_va, y_ta_va=y_ta_va,
            X_wk_va=X_wk_va, y_wk_va=y_wk_va,
            X_tp_va=X_tp_va, y_tp_va=y_tp_va,
        )
        print(f"Saved features -> {args.features_out} ({args.features_out.stat().st_size / 1024:.1f} KB)")

    X_va = np.concatenate([X_ta_va, X_wk_va, X_tp_va], axis=0)
    y_va = np.concatenate([y_ta_va, y_wk_va, y_tp_va], axis=0)
    # Carve 15% stratified calibration split from X_tr so X_va stays 100% untouched
    fit_idx, cal_idx = [], []
    cal_rng = np.random.default_rng(args.seed + 7)
    for c in range(SMART_NUM_CLASSES):
        c_idx = np.where(y_tr == c)[0]
        cal_rng.shuffle(c_idx)
        n_cal = max(1, int(round(0.15 * len(c_idx)))) if len(c_idx) > 1 else 0
        cal_idx.extend(c_idx[:n_cal].tolist())
        fit_idx.extend(c_idx[n_cal:].tolist())
    X_fit, y_fit = X_tr[fit_idx], y_tr[fit_idx]
    X_cal, y_cal = X_tr[cal_idx], y_tr[cal_idx]
    print(f"Fit={len(X_fit)} Cal={len(X_cal)} counts={dict(zip(SMART_ACTIONS, np.bincount(y_tr, minlength=7).tolist()))}")
    print(f"Val={len(X_va)} counts={dict(zip(SMART_ACTIONS, np.bincount(y_va, minlength=7).tolist()))}")
    print(f"  slices: tart_P004={len(y_ta_va)} | wiki_val={len(y_wk_va)} | traps_val={len(y_tp_va)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, object] = {
        "actions": list(SMART_ACTIONS),
        "feature_dim": SMART_FEATURE_DIM,
        "data_sources": {
            "real_tartanair_v2_P000_P001_P003_vs_P004": "CC BY 4.0 (aligned nadir RGB + float32 meter depth)",
            "wikimedia_starter_206": "REAL MobileNetV3 ONNX probs + ASSUMED class physics",
            "adversarial_traps": "SYNTHETIC deceptive RGB-vs-Depth, calm mirror water, ripple, NFZ/NLZ, 1-3% batt, RTH loss",
            "excluded": ["UAVid-2020 (CC BY-NC-SA 4.0)"],
        },
        "train_counts": dict(zip(SMART_ACTIONS, np.bincount(y_tr, minlength=7).tolist())),
        "val_counts": dict(zip(SMART_ACTIONS, np.bincount(y_va, minlength=7).tolist())),
        "models": {},
    }

    # 1. Softmax Linear Baseline
    print("\n[1/4] Training Softmax Linear Baseline...", flush=True)
    lin = _train_linear(X_fit, y_fit, X_cal, y_cal, seed=args.seed)
    lin_p = lin.save_npz(args.out_dir / "linear_fp32.npz", int8=False)

    # 2. Smart MLP FP32
    print("[2/4] Training Smart MLP (22->48->24->7, AdamW + Cosine LR)...", flush=True)
    mlp_fp32 = _train_mlp(X_fit, y_fit, X_cal, y_cal, hidden=(48, 24), epochs=280, lr=0.012, seed=args.seed)
    mlp_fp32_p = mlp_fp32.save_npz(args.out_dir / "smart_mlp_fp32.npz", int8=False)

    # 3. Smart MLP INT8
    print("[3/4] Quantizing Smart MLP -> symmetric INT8...", flush=True)
    mlp_int8_p = mlp_fp32.save_npz(args.out_dir / "smart_mlp_int8.npz", int8=True)
    mlp_int8 = SmartDecisionMLP.load_npz(mlp_int8_p)

    # 4. Pure-NumPy Multiclass GBDT
    print(f"[4/4] Training Pure-NumPy Multiclass GBDT ({args.gbdt_rounds} rounds x 7 classes, depth 4)...", flush=True)
    gbdt = _train_gbdt_numpy(X_fit, y_fit, X_cal, y_cal, n_rounds=args.gbdt_rounds, max_depth=4, learning_rate=0.25)
    gbdt_p = gbdt.save_json(args.out_dir / "smart_gbdt.json")

    candidates = [
        ("linear_fp32", lin, lin_p),
        ("smart_mlp_fp32", mlp_fp32, mlp_fp32_p),
        ("smart_mlp_int8", mlp_int8, mlp_int8_p),
        ("smart_gbdt_json", gbdt, gbdt_p),
    ]

    print("\n=== Benchmark Summary (RAW ML, zero post-gate masking!) ===")
    for name, model, path in candidates:
        comb_raw = _eval_slice(model, X_va, y_va, use_floor=False)
        comb_floored = _eval_slice(model, X_va, y_va, use_floor=True)
        entry = {
            "artifact": path.name,
            "size_bytes": path.stat().st_size,
            "latency_us": _benchmark_latency_us(model, X_va),
            "temperature": model.temperature,
            "land_ok_conf_floor": model.land_ok_conf_floor,
            "combined_raw": comb_raw,
            "combined_conf_floored": comb_floored,
            "heldout_tartanair_P004_raw": _eval_slice(model, X_ta_va, y_ta_va, use_floor=False),
            "heldout_wikimedia_val_raw": _eval_slice(model, X_wk_va, y_wk_va, use_floor=False),
            "adversarial_traps_raw": _eval_slice(model, X_tp_va, y_tp_va, use_floor=False),
            "confusion_raw": _confusion(y_va, np.argmax(model.forward_probs(X_va), axis=1)),
        }
        report["models"][name] = entry
        print(
            f"  {name:16s} | {entry['size_bytes']/1024:5.1f} KB | {entry['latency_us']:6.1f} us | "
            f"acc={comb_raw['acc']:.4f} f1={comb_raw['macro_f1']:.4f} "
            f"raw_FS={comb_raw['false_land_on_hazard']} floored_FS={comb_floored['false_land_on_hazard']} | "
            f"P004={entry['heldout_tartanair_P004_raw']['acc']:.3f} "
            f"wiki={entry['heldout_wikimedia_val_raw']['acc']:.3f} "
            f"traps={entry['adversarial_traps_raw']['acc']:.3f} | "
            f"ECE={comb_raw['ece']:.4f} T={model.temperature:.2f} thr={model.land_ok_conf_floor:.2f}"
        )

    rep_path = args.out_dir / "benchmark_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved artifacts & report -> {args.out_dir}")


if __name__ == "__main__":
    main()
