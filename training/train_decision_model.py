"""
Local CPU trainer for the tiny (<5 KB) INT8 RGB+Depth Decision MLP.
Zero PyTorch / zero GPU needed — trains in ~1–3 seconds using pure NumPy Adam!

Uses REAL MobileNetV3-Small ONNX probabilities from the 206 curated starter images
(if models/v0.1-mobilenetv3-small exists) paired with SYNTHETIC depth/NIR/battery
profiles per surface class + explicit RGB-vs-Depth conflict cases (e.g., dense green
canopy fooling RGB as SAFE_LAND while depth porosity exposes fall-through gaps!).

IMPORTANT: Depth/NIR/battery pairings are marked SYNTHETIC_ASSUMED_FOR_PIPELINE_VALIDATION.
Replace with real aligned TartanAir V2 / flight-log RGB+Depth pairs before flight use!
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from decision_model import (
    DECISION_LABELS,
    FEATURE_DIM,
    HIDDEN_DIM,
    NUM_CLASSES,
    TinyDecisionMLP,
    extract_features,
    save_decision_model_npz,
)
from training.onnx_advisor import ONNXSurfaceAdvisor

CLASSES_7 = ("GLASS_GLARE", "LOOSE_CANOPY", "MUD_SWAMP", "SAFE_LAND", "SINKHOLE", "SOLID_BRANCH", "WATER")
assert CLASSES_7 == tuple(c.value for c in ONNXSurfaceAdvisor.CANONICAL_7), "CLASSES_7 mismatch with ONNXSurfaceAdvisor.CANONICAL_7"


def _sample_depth_profile(cls: str, rng: np.random.Generator) -> Tuple[float, float, float, float, float, bool, float]:
    """Return (dropout, porosity, std_m, slope_deg, sharp, ripple, nir). ASSUMED/SYNTHETIC."""
    if cls == "SAFE_LAND":
        return (
            float(rng.uniform(0.0, 0.08)),
            float(rng.uniform(0.0, 0.06)),
            float(rng.uniform(0.005, 0.05)),
            float(rng.uniform(0.0, 8.0)),
            float(rng.uniform(45.0, 220.0)),
            False,
            float(rng.uniform(0.45, 0.72)),
        )
    if cls == "WATER":
        return (
            float(rng.uniform(0.40, 0.98)),
            float(rng.uniform(0.0, 0.25)),
            float(rng.uniform(0.02, 0.25)),
            float(rng.uniform(0.0, 5.0)),
            float(rng.uniform(15.0, 140.0)),
            bool(rng.random() < 0.75),
            float(rng.uniform(0.05, 0.24)),
        )
    if cls == "LOOSE_CANOPY":
        return (
            float(rng.uniform(0.05, 0.28)),
            float(rng.uniform(0.20, 0.65)),
            float(rng.uniform(0.18, 0.65)),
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
            float(rng.uniform(18.0, 48.0)),
            float(rng.uniform(40.0, 200.0)),
            False,
            float(rng.uniform(0.30, 0.58)),
        )
    if cls == "GLASS_GLARE":
        return (
            float(rng.uniform(0.30, 0.92)),
            float(rng.uniform(0.0, 0.20)),
            float(rng.uniform(0.0, 0.20)),
            float(rng.uniform(0.0, 10.0)),
            float(rng.uniform(2.0, 40.0)),
            False,
            float(rng.uniform(0.15, 0.55)),
        )
    if cls == "MUD_SWAMP":
        return (
            float(rng.uniform(0.10, 0.42)),
            float(rng.uniform(0.05, 0.20)),
            float(rng.uniform(0.03, 0.14)),
            float(rng.uniform(0.0, 12.0)),
            float(rng.uniform(25.0, 130.0)),
            bool(rng.random() < 0.20),
            float(rng.uniform(0.12, 0.34)),
        )
    # SOLID_BRANCH -> not normal flat SAFE_LAND (perch only -> ESCALATE_LLM)
    return (
        float(rng.uniform(0.05, 0.22)),
        float(rng.uniform(0.02, 0.10)),
        float(rng.uniform(0.04, 0.14)),
        float(rng.uniform(5.0, 24.0)),
        float(rng.uniform(60.0, 220.0)),
        False,
        float(rng.uniform(0.30, 0.52)),
    )


def _get_real_cnn_probs(data_dir: Path, manifest_path: Path, model_dir: Path) -> List[Tuple[str, str, np.ndarray]]:
    onnx_p = model_dir / "surface_guard_mobilenetv3_small.onnx"
    lbl_p = model_dir / "labels.json"
    use_ort = onnx_p.exists() and lbl_p.exists()
    adv = ONNXSurfaceAdvisor(onnx_p, lbl_p, safe_thresh=0.0) if use_ort else None
    rows = list(csv.DictReader(open(manifest_path, newline="", encoding="utf-8")))
    out = []
    for r in rows:
        cls, split = r["class"], r.get("split", "train")
        img_p = data_dir / r["local_path"]
        if adv is not None and img_p.exists():
            rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
            _, _, probs = adv.predict_probs(rgb)
        else:
            probs = np.full(7, 0.03, dtype=np.float32)
            probs[CLASSES_7.index(cls)] = 0.82
        out.append((split, cls, probs))
    return out


def build_dataset(base_samples: List[Tuple[str, str, np.ndarray]], seed: int = 42, mult: int = 12):
    rng = np.random.default_rng(seed)
    X_tr, y_tr, X_va, y_va = [], [], [], []

    for split, cls, cnn_p in base_samples:
        for _ in range(mult):
            dp, po, std_m, slope, sharp, ripple, nir = _sample_depth_profile(cls, rng)
            batt = float(rng.uniform(4.0, 95.0))
            rth_margin = float(rng.uniform(-25.0, 65.0))
            # Label assignment grounded in Surface Guard safety rules:
            # 0=LAND_CANDIDATE, 1=REJECT_HAZARD, 2=ESCALATE_LLM
            rgb_top = CLASSES_7[int(np.argmax(cnn_p))]
            rgb_conf = float(np.max(cnn_p))
            if sharp < 25.0 or ripple or dp > 0.35 or po > 0.20:
                target = 1  # Hard physical reject
            elif rth_margin <= 3.0 or batt <= 8.0 or cls == "SOLID_BRANCH":
                target = 2  # Borderline RTH / emergency perch -> wake thinking LLM
            elif cls == "SAFE_LAND" and rgb_top == "SAFE_LAND" and rgb_conf >= 0.70 and slope <= 10.0:
                target = 0  # Clean flat safe agreement
            elif cls == "SAFE_LAND" and (rgb_top != "SAFE_LAND" or slope > 10.0):
                target = 2  # Ambiguous / RGB vs depth mismatch -> escalate to LLM
            else:
                target = 1

            feat = extract_features(cnn_p, dp, po, std_m, slope, sharp, ripple, nir, batt, rth_margin)
            if split == "val":
                X_va.append(feat)
                y_va.append(target)
            else:
                X_tr.append(feat)
                y_tr.append(target)

        # Inject explicit RGB-vs-Depth conflict traps for all deceptive hazards
        traps = {
            "LOOSE_CANOPY": (0.97, 0.12, 0.38, 0.35, 16.0, 150.0, False, 0.72),
            "WATER": (0.95, 0.65, 0.10, 0.08, 2.0, 90.0, True, 0.12),
            "MUD_SWAMP": (0.90, 0.38, 0.14, 0.08, 5.0, 75.0, False, 0.18),
            "GLASS_GLARE": (0.92, 0.55, 0.08, 0.05, 2.0, 8.0, False, 0.45),
        }
        if cls in traps:
            safe_p, dp, po, std_m, slope, sharp, ripple, nir = traps[cls]
            rem = (1.0 - safe_p) / 6.0
            fake_safe_p = np.full(7, rem, dtype=np.float32)
            fake_safe_p[CLASSES_7.index("SAFE_LAND")] = safe_p
            feat_trap = extract_features(fake_safe_p, dp, po, std_m, slope, sharp, ripple, nir, 60.0, 30.0)
            if split == "val":
                X_va.append(feat_trap); y_va.append(1)
            else:
                X_tr.append(feat_trap); y_tr.append(1)

    return (
        np.stack(X_tr).astype(np.float32),
        np.array(y_tr, dtype=np.int64),
        np.stack(X_va).astype(np.float32),
        np.array(y_va, dtype=np.int64),
    )


def train_mlp_numpy(X_tr, y_tr, X_va, y_va, epochs: int = 180, lr: float = 0.015, seed: int = 42):
    rng = np.random.default_rng(seed)
    w1 = rng.normal(0.0, np.sqrt(2.0 / FEATURE_DIM), (FEATURE_DIM, HIDDEN_DIM)).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, dtype=np.float32)
    w2 = rng.normal(0.0, np.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, NUM_CLASSES)).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, dtype=np.float32)

    # Inverse-frequency class weights (emphasize safe hazard rejection)
    counts = np.bincount(y_tr, minlength=NUM_CLASSES).astype(np.float32)
    cw = counts.sum() / (NUM_CLASSES * np.maximum(counts, 1.0))

    # Minimal Adam optimizer
    params = [w1, b1, w2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    n = len(X_tr)
    y_oh = np.eye(NUM_CLASSES, dtype=np.float32)[y_tr]
    sw = cw[y_tr][:, None]

    best_va = -1.0
    best_params = None

    for ep in range(1, epochs + 1):
        z1 = X_tr @ w1 + b1
        h1 = np.maximum(0.0, z1)
        logits = h1 @ w2 + b2
        s = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(s) / np.sum(np.exp(s), axis=1, keepdims=True)

        dlogits = ((probs - y_oh) * sw) / n
        gw2 = h1.T @ dlogits + 1e-4 * w2
        gb2 = np.sum(dlogits, axis=0)
        dh1 = dlogits @ w2.T
        dz1 = dh1 * (z1 > 0.0)
        gw1 = X_tr.T @ dz1 + 1e-4 * w1
        gb1 = np.sum(dz1, axis=0)

        for i, (p, g) in enumerate(zip(params, (gw1, gb1, gw2, gb2))):
            m[i] = 0.9 * m[i] + 0.1 * g
            v[i] = 0.999 * v[i] + 0.001 * (g * g)
            mh = m[i] / (1.0 - 0.9 ** ep)
            vh = v[i] / (1.0 - 0.999 ** ep)
            p -= lr * mh / (np.sqrt(vh) + 1e-8)

        if ep % 20 == 0 or ep == epochs:
            val_preds = np.argmax(TinyDecisionMLP(w1, b1, w2, b2).forward_probs(X_va), axis=1)
            va_acc = float(np.mean(val_preds == y_va))
            haz = y_va == 1
            fs = int(np.sum((val_preds == 0) & haz))
            score = va_acc - 2.0 * (fs / max(1, int(np.sum(haz))))
            if score >= best_va:
                best_va = score
                best_params = tuple(p.copy() for p in params)
            print(f"ep {ep:03d}/{epochs} | val_acc={va_acc:.3f} | false_land_on_hazard={fs}/{int(np.sum(haz))}")

    return best_params


def evaluate(label: str, mlp: TinyDecisionMLP, X_va, y_va) -> dict:
    t0 = time.perf_counter()
    for i in range(len(X_va)):
        mlp.forward_probs(X_va[i : i + 1])
    us_per = (time.perf_counter() - t0) * 1e6 / max(1, len(X_va))
    preds = np.argmax(mlp.forward_probs(X_va), axis=1)
    acc = float(np.mean(preds == y_va))
    haz = y_va == 1
    fs = int(np.sum((preds == 0) & haz))
    print(f"[{label}] val_acc={acc:.3f} | false_land_on_hazard={fs}/{int(np.sum(haz))} | latency={us_per:.1f} us/sample")
    return {"acc": round(acc, 4), "false_land_on_hazard": fs, "latency_us": round(us_per, 1)}


def main() -> None:
    data_root = Path(os.environ.get("DIDMI_DATA_ROOT", str(_ROOT / "data")))
    ap = argparse.ArgumentParser(description="Train tiny pure-NumPy RGB+Depth Decision MLP")
    ap.add_argument("--data-dir", type=Path, default=data_root / "processed" / "hf_starter_206")
    ap.add_argument("--model-dir", type=Path, default=_ROOT / "models" / "v0.1-mobilenetv3-small")
    ap.add_argument("--out-dir", type=Path, default=_ROOT / "models" / "decision-mlp-v0.1")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--features-npz", type=Path, default=None, help="Optional real TartanAir V2 feature NPZ (X_tr,y_tr,X_va,y_va)")
    args = ap.parse_args()

    if args.features_npz is not None:
        z = np.load(str(args.features_npz))
        X_tr, y_tr, X_va, y_va = z["X_tr"], z["y_tr"], z["X_va"], z["y_va"]
        depth_src = f"REAL_FEATURES_NPZ:{args.features_npz.name}"
    else:
        base = _get_real_cnn_probs(args.data_dir, args.data_dir / "manifest.csv", args.model_dir)
        X_tr, y_tr, X_va, y_va = build_dataset(base)
        depth_src = "SYNTHETIC_ASSUMED_FOR_PIPELINE_VALIDATION"
    print(f"Dataset ready | src={depth_src} | train={len(X_tr)} | val={len(X_va)} | counts={np.bincount(y_tr, minlength=3).tolist()}")

    w1, b1, w2, b2 = train_mlp_numpy(X_tr, y_tr, X_va, y_va, epochs=args.epochs)
    fp32_path = save_decision_model_npz(args.out_dir / "decision_mlp_fp32.npz", w1, b1, w2, b2, int8=False)
    int8_path = save_decision_model_npz(args.out_dir / "decision_mlp_int8.npz", w1, b1, w2, b2, int8=True)

    m_fp32 = TinyDecisionMLP.load_npz(fp32_path)
    m_int8 = TinyDecisionMLP.load_npz(int8_path)
    r_fp32 = evaluate("FP32", m_fp32, X_va, y_va)
    r_int8 = evaluate("INT8", m_int8, X_va, y_va)

    meta = {
        "labels": list(DECISION_LABELS),
        "feature_dim": FEATURE_DIM,
        "hidden_dim": HIDDEN_DIM,
        "params": int(w1.size + b1.size + w2.size + b2.size),
        "depth_source": depth_src,
        "fp32_bytes": fp32_path.stat().st_size,
        "int8_bytes": int8_path.stat().st_size,
        "fp32_eval": r_fp32,
        "int8_eval": r_int8,
    }
    (args.out_dir / "decision_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved FP32 ({meta['fp32_bytes']} B) & INT8 ({meta['int8_bytes']} B) -> {args.out_dir}")


if __name__ == "__main__":
    main()
