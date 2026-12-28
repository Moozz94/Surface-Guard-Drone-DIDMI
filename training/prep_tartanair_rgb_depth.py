"""
Extract REAL aligned nadir RGB + float32 meter Depth features from TartanAir V2
(`TerrainBlending/Data_easy/*_lcam_bottom.zip`) for training the tiny Decision MLP.

Trajectory-grouped split (zero frame leakage):
  - Train: P000, P001, P003
  - Val:   P004 (held-out)

No raw imagery is written to disk — reads directly from the zip archives and outputs
one compact feature NPZ (`models/` or `data/processed/`, both gitignored).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from decision_model import extract_features
from surface_detector import SurfaceDetector
from training.onnx_advisor import ONNXSurfaceAdvisor
from water_physics import compute_image_sharpness

CLASSES_7 = ("GLASS_GLARE", "LOOSE_CANOPY", "MUD_SWAMP", "SAFE_LAND", "SINKHOLE", "SOLID_BRANCH", "WATER")
VAL_TRAJS = {"P004"}


def _decode_tartanair_depth_m(png_bytes: bytes) -> np.ndarray:
    """TartanAir V2 stores depth (meters) as little-endian float32 packed into RGBA bytes."""
    arr = np.asarray(Image.open(io.BytesIO(png_bytes)))
    if arr.ndim == 3 and arr.shape[2] == 4:
        return np.ascontiguousarray(arr).view(np.float32).squeeze(-1)
    return arr.astype(np.float32)


def _cnn_probs(adv: ONNXSurfaceAdvisor | None, rgb: np.ndarray) -> np.ndarray:
    if adv is None:
        return np.full(7, 1.0 / 7.0, dtype=np.float32)
    img = adv._resize_rgb(rgb).astype(np.float32) / 255.0
    x = (img.transpose(2, 0, 1)[None, ...] - adv.mean) / adv.std
    logits = np.asarray(adv.sess.run(None, {adv.input_name: x})[0][0], dtype=np.float32)
    s = logits - np.max(logits)
    e = np.exp(s)
    return (e / np.sum(e)).astype(np.float32)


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


def _label_patch(
    cnn_p: np.ndarray,
    dropout: float,
    porosity: float,
    depth_std: float,
    slope_deg: float,
    sharpness_var: float,
    battery_pct: float,
    rth_margin_pct: float,
) -> int:
    """
    Safety-grounded target label from REAL geometry + RGB model agreement:
      0 = LAND_CANDIDATE  (flat, low porosity/dropout, sharp, safe margin, RGB agrees)
      1 = REJECT_HAZARD   (blurry, rough, steep, porous, or high dropout)
      2 = ESCALATE_LLM    (geometry OK but RGB uncertain/disagrees, or tight RTH/battery)
    """
    if sharpness_var < 25.0 or dropout > 0.35 or porosity > 0.15 or depth_std > 0.14 or slope_deg > 12.0:
        return 1
    if rth_margin_pct <= 3.0 or battery_pct <= 10.0:
        return 2
    rgb_top = CLASSES_7[int(np.argmax(cnn_p))]
    rgb_conf = float(np.max(cnn_p))
    if rgb_top == "SAFE_LAND" and rgb_conf >= 0.70 and slope_deg <= 10.0 and depth_std <= 0.10:
        return 0
    return 2


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract real TartanAir V2 RGB+Depth feature NPZ")
    ap.add_argument(
        "--tartanair-dir",
        type=Path,
        default=Path(r"G:\office\Moozz\DIDMI\data\raw\commercial\tartanair_v2\TerrainBlending\Data_easy"),
    )
    ap.add_argument("--model-dir", type=Path, default=_ROOT / "models" / "v0.1-mobilenetv3-small")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path(r"G:\office\Moozz\DIDMI\data\processed\tartanair_decision_features.npz"),
    )
    ap.add_argument("--max-frames", type=int, default=240, help="Evenly sampled frames across trajectories")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    onnx_p = args.model_dir / "surface_guard_mobilenetv3_small.onnx"
    lbl_p = args.model_dir / "labels.json"
    adv = ONNXSurfaceAdvisor(onnx_p, lbl_p, safe_thresh=0.0) if (onnx_p.exists() and lbl_p.exists()) else None
    print("Using real MobileNetV3 ONNX:", adv is not None)

    rng = np.random.default_rng(args.seed)
    X_tr: List[np.ndarray] = []
    y_tr: List[int] = []
    X_va: List[np.ndarray] = []
    y_va: List[int] = []

    with zipfile.ZipFile(args.tartanair_dir / "image_lcam_bottom.zip") as zi, \
         zipfile.ZipFile(args.tartanair_dir / "depth_lcam_bottom.zip") as zd:
        inames = sorted(n for n in zi.namelist() if n.endswith(".png"))
        dnames = sorted(n for n in zd.namelist() if n.endswith(".png"))
        assert len(inames) == len(dnames), "Image/depth count mismatch"
        step = max(1, len(inames) // max(1, args.max_frames))
        chosen = list(range(0, len(inames), step))[: args.max_frames]

        for idx in chosen:
            traj = inames[idx].split("/")[2]
            is_val = traj in VAL_TRAJS
            rgb_full = np.asarray(Image.open(io.BytesIO(zi.read(inames[idx]))).convert("RGB"), dtype=np.uint8)
            dep_full = _decode_tartanair_depth_m(zd.read(dnames[idx]))

            # 4 non-overlapping 256x256 nadir crops per 640x640 frame (covers flat & rough zones)
            crops = [(64, 64), (64, 320), (320, 64), (320, 320)]
            for r0, c0 in crops:
                rgb = rgb_full[r0 : r0 + 256, c0 : c0 + 256]
                dep = dep_full[r0 : r0 + 256, c0 : c0 + 256]
                alt_med = float(np.median(dep[np.isfinite(dep)])) if np.any(np.isfinite(dep)) else 5.0
                dropout, porosity, d_std, slope_deg = _geometry_metrics(dep, alt_med)
                sharp = compute_image_sharpness(rgb)
                rf, gf, bf = rgb[..., 0].astype(np.float32) / 255.0, rgb[..., 1].astype(np.float32) / 255.0, rgb[..., 2].astype(np.float32) / 255.0
                nir_proxy = float(np.mean(np.clip(0.55 * gf + 0.35 * rf - 0.30 * bf, 0.0, 1.0)))
                cnn_p = _cnn_probs(adv, rgb)
                # Random flight battery & RTH margin context
                batt = float(rng.uniform(4.0, 95.0))
                rth_margin = float(rng.uniform(-25.0, 65.0))
                lbl = _label_patch(cnn_p, dropout, porosity, d_std, slope_deg, sharp, batt, rth_margin)
                feat = extract_features(cnn_p, dropout, porosity, d_std, slope_deg, sharp, False, nir_proxy, batt, rth_margin)
                if is_val:
                    X_va.append(feat)
                    y_va.append(lbl)
                else:
                    X_tr.append(feat)
                    y_tr.append(lbl)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    X_tr_a, y_tr_a = np.stack(X_tr).astype(np.float32), np.array(y_tr, dtype=np.int64)
    X_va_a, y_va_a = np.stack(X_va).astype(np.float32), np.array(y_va, dtype=np.int64)
    np.savez_compressed(str(args.out), X_tr=X_tr_a, y_tr=y_tr_a, X_va=X_va_a, y_va=y_va_a)
    print(f"Saved {args.out} ({args.out.stat().st_size/1024:.1f} KB)")
    print(f"  train={len(X_tr_a)} counts={np.bincount(y_tr_a, minlength=3).tolist()} (P000/P001/P003)")
    print(f"  val  ={len(X_va_a)} counts={np.bincount(y_va_a, minlength=3).tolist()} (held-out P004)")
    meta = {
        "source": "REAL_TARTANAIR_V2_TERRAINBLENDING_LCAM_BOTTOM",
        "license": "CC BY 4.0 (data) / MIT (toolkit)",
        "val_trajs": sorted(VAL_TRAJS),
        "train_count": int(len(X_tr_a)),
        "val_count": int(len(X_va_a)),
        "train_label_counts": np.bincount(y_tr_a, minlength=3).tolist(),
        "val_label_counts": np.bincount(y_va_a, minlength=3).tolist(),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
