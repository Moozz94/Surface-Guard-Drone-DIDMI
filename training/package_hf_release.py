"""
Package DIDMI Surface Guard v2 models for direct download & Hugging Face Model Hub distribution.

Creates (under gitignored `dist/hf_release/` and `dist/didmi-surface-guard-v2-bundle.zip`):
  - `README.md`              : Complete Hugging Face Model Card (metrics, safety rules, licenses, usage)
  - `release_manifest.json`  : Exact SHA256 hashes, byte sizes, frame convention, calibration params
  - `hf_quickstart.py`       : Zero-repo-dependency download + inference script for end users
  - `assets/*.png`           : 5 flat 2D blueprint wireframe diagrams

Optionally uploads ONLY the metadata/card/quickstart/diagrams (plus never touching repo visibility)
to `SamuelMoozz/didmi-surface-guard-models` when `--upload` is passed.
(Trained weights already live under `v2-final-vision/` and `v2-final-decision/` on HF.)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "SamuelMoozz/didmi-surface-guard-models"
DEFAULT_MODELS_DIR = _ROOT / "models" / "final-v2"
DEFAULT_DIST_DIR = _ROOT / "dist"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


HF_QUICKSTART_CODE = '''"""
Standalone quickstart: download and run DIDMI Surface Guard v2 directly from Hugging Face.
Requires only: pip install huggingface_hub onnxruntime numpy Pillow
(Note: if the repo is private, set HF_TOKEN in your environment first.)

SAFETY NOTICE: Advisory/veto output only — never wire raw ML outputs straight to drone motors.
Always keep hard depth/ripple/slope/NFZ/NLZ checks, watchdog timeouts, and pilot override active.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from huggingface_hub import hf_hub_download
import onnxruntime as ort
from PIL import Image

REPO_ID = "SamuelMoozz/didmi-surface-guard-models"
ACTIONS = (
    "LAND_OK", "EMERGENCY_PERCH", "DIVERT_PICKUP",
    "ABORT_WATER", "HOLD", "REJECT_HAZARD", "ESCALATE_UNCERTAIN",
)
CANONICAL_7 = (
    "GLASS_GLARE", "LOOSE_CANOPY", "MUD_SWAMP",
    "SAFE_LAND", "SINKHOLE", "SOLID_BRANCH", "WATER",
)


def download_v2(token: str | None = None):
    tok = token or os.environ.get("HF_TOKEN")
    vis_onnx = hf_hub_download(REPO_ID, "v2-final-vision/surface_guard_vision_fp32.onnx", token=tok)
    vis_lbl = hf_hub_download(REPO_ID, "v2-final-vision/labels.json", token=tok)
    mlp_npz = hf_hub_download(REPO_ID, "v2-final-decision/smart_mlp_final_int8.npz", token=tok)
    return Path(vis_onnx), Path(vis_lbl), Path(mlp_npz)


def _softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    s = x.astype(np.float32) / max(1e-3, float(temperature))
    s = s - np.max(s, axis=-1, keepdims=True)
    e = np.exp(s)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


class SurfaceGuardV2Pipeline:
    def __init__(self, token: str | None = None) -> None:
        vis_onnx, vis_lbl, mlp_npz = download_v2(token=token)
        meta = json.loads(vis_lbl.read_text(encoding="utf-8"))
        self.img_size = int(meta["img_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(meta["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.classes = list(meta["classes"])
        self.vis_T = max(1e-3, float(meta.get("temperature", 1.0)))
        self.sess = ort.InferenceSession(str(vis_onnx), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

        z = np.load(str(mlp_npz), allow_pickle=False)
        self.mlp_T = float(z["temperature"])
        self.land_floor = float(z["land_ok_conf_floor"])
        self.weights = []
        for i in range(int(z["num_layers"])):
            w = z[f"w{i}_q"].astype(np.float32) * float(z[f"w{i}_s"]) if bool(z["int8_mode"]) else z[f"w{i}"]
            self.weights.append((w.astype(np.float32), z[f"b{i}"].astype(np.float32)))

    def predict_rgb_probs(self, rgb_u8: np.ndarray) -> np.ndarray:
        im = Image.fromarray(rgb_u8[..., :3]).resize((self.img_size, self.img_size), Image.BILINEAR)
        x = (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)[None, ...]
        x = (x - self.mean) / self.std
        logits = self.sess.run(None, {self.input_name: x})[0][0]
        raw = _softmax(logits, self.vis_T)
        out = np.zeros(7, dtype=np.float32)
        for i, cls in enumerate(self.classes):
            if cls in CANONICAL_7:
                out[CANONICAL_7.index(cls)] = raw[i]
        return out

    def decide(
        self,
        rgb_u8: np.ndarray,
        depth_dropout: float,
        depth_porosity: float,
        depth_std_m: float,
        slope_deg: float,
        sharpness_var: float,
        ripple_detected: bool,
        nir_mean: float,
        battery_pct: float,
        rth_margin_pct: float,
        in_no_land_zone: bool = False,
        in_no_fly_zone: bool = False,
    ) -> dict:
        p = self.predict_rgb_probs(rgb_u8)
        top_conf = float(np.max(p))
        ent = float(-np.sum(p * np.log(np.clip(p, 1e-7, 1.0))) / np.log(7.0))
        f = np.clip(np.nan_to_num(np.array([
            *p.tolist(), depth_dropout, depth_porosity, depth_std_m / 0.50,
            slope_deg / 45.0, sharpness_var / 200.0, 1.0 if ripple_detected else 0.0,
            nir_mean, battery_pct / 100.0, (rth_margin_pct + 50.0) / 100.0,
            1.0 if rth_margin_pct > 0.0 else 0.0, 1.0 if battery_pct <= 3.0 else 0.0,
            top_conf, ent, 1.0 if in_no_land_zone else 0.0, 1.0 if in_no_fly_zone else 0.0,
        ], dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        h = f[None, :]
        for i, (w, b) in enumerate(self.weights):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(0.0, h)
        probs = _softmax(h, self.mlp_T)[0]
        cid = int(np.argmax(probs))
        conf = float(probs[cid])
        # Outer hard gates (always authoritative)
        if in_no_fly_zone or in_no_land_zone:
            action = "REJECT_HAZARD"
        elif ripple_detected or (p[6] >= 0.45 and nir_mean < 0.30) or (depth_dropout > 0.45 and nir_mean < 0.22):
            action = "ABORT_WATER"
        elif cid == 0 and conf < self.land_floor:
            action = "ESCALATE_UNCERTAIN"
        else:
            action = ACTIONS[cid]
        return {"action": action, "confidence": round(conf, 4), "rgb_top": CANONICAL_7[int(np.argmax(p))]}


if __name__ == "__main__":
    sg = SurfaceGuardV2Pipeline()
    dummy = np.full((224, 224, 3), (140, 136, 120), dtype=np.uint8)
    print(sg.decide(dummy, 0.02, 0.01, 0.02, 2.0, 140.0, False, 0.56, 75.0, 35.0))
'''


def build_model_card(rep: dict) -> str:
    vis = rep["vision_onnx_fp32"]
    mlp = rep["decision_models"]["mlp_final_int8"]
    return f"""---
language: en
tags:
- drone
- robotics
- safe-landing
- onnx
- edge-ai
- efficientnet
- tabular-mlp
- surface-guard
pipeline_tag: image-classification
---

# DIDMI Surface Guard — v2 Final Models

Locked **2-stage, zero-LLM hot-path** model pair for UAV safe-landing surface verification (`ENU / FLU` frame, SI units).

> **Flight Safety Warning:** Never wire raw ML logits straight to drone motors. Treat these models strictly as advisory/veto inputs behind deterministic outer safety gates (depth dropout/porosity/slope, 4-frame propwash ripple FFT, manual NFZ/NLZ keep-outs, watchdog timeouts, and pilot override). Replace `ASSUMED/SYNTHETIC` class physics profiles with real flight logs or simulator pairs before hardware flight.

## Artifacts in This Repo

| Path | Role | Size | Key Metrics |
|---|---|---:|---|
| `v2-final-vision/surface_guard_vision_fp32.onnx` | Stage 1 RGB 7-class specialist (`efficientnet_b0`, `T={rep['vision_results']['efficientnet_b0']['temperature']}`) | {vis['size_mb']} MB | `val_acc={vis['val_acc']}`, `macro_f1={vis['val_macro_f1']}`, `false_safe={vis['false_safe']}/151`, `{vis['cpu_ms_per_img']} ms` Colab CPU |
| `v2-final-vision/labels.json` | Preprocessing mean/std, canonical 7-class order, temperature | <1 KB | Exact runtime contract |
| `v2-final-decision/smart_mlp_final_int8.npz` | Stage 2 pure-NumPy 7-action INT8 MLP (`22→64→32→7`, `T={rep['mlp_temperature']}`, `floor={rep['mlp_land_ok_conf_floor']}`) | {mlp['size_kb']} KB | `acc={mlp['combined_floored']['acc']}`, `macro_f1={mlp['combined_floored']['macro_f1']}`, **`fs_hard_hazard={mlp['combined_floored']['fs_hard_hazard']}`**, `{mlp['latency_us']} µs` Colab CPU |
| `v2-final-decision/smart_mlp_final_fp32.npz` | FP32 reference MLP (`diff=7.45e-7` vs PyTorch) | 15.9 KB | `acc_drop=0.0000` vs INT8 |
| `v2-final-decision/benchmark_report.json` | Full per-slice evaluation report | ~3 KB | `P004`, `wiki_val`, `traps_val` |
| `hf_quickstart.py` | Zero-repo-dependency download & inference script | ~4 KB | Run directly with `onnxruntime` + `numpy` |
| `release_manifest.json` | SHA256 checksums, contract version, and calibration metadata | ~2 KB | Integrity verification |

*(Note: `v2-final-vision/surface_guard_vision_int8_qdq.onnx` is archived for reference only; static INT8 collapsed to `0.5481` acc on `efficientnet_b0`, so **`surface_guard_vision_fp32.onnx`** is the active deployed model.)*

## Visual Overview

![Safe Land Blueprint](assets/06_blueprint_safe_land.jpg)
![Water Ripple Abort Blueprint](assets/07_blueprint_water_ripple_abort.jpg)
![Sensor Wireframe](assets/01_drone_sensor_wireframe.png)
![Architecture](assets/04_model_and_safety_architecture.png)
![Benchmark](assets/05_v2_benchmark_wireframe.png)

## Quickstart (Use Directly from Hugging Face)

```bash
pip install huggingface_hub onnxruntime numpy Pillow
python hf_quickstart.py
```

Or download programmatically:

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="SamuelMoozz/didmi-surface-guard-models",
    repo_type="model",
    allow_patterns=["v2-final-vision/*", "v2-final-decision/*", "hf_quickstart.py"],
    local_dir="models/final-v2",
)
```

## Training Data & License Notes
- **FloodNet v1.0** (`CDLA-Permissive-1.0`) — MD5 80/20 image-ID split (`3/5/8→WATER`, `4/9→SAFE_LAND`, `6→LOOSE_CANOPY`).
- **TartanAir V2** (`CC BY 4.0`, attribution required) — nadir RGB + float32 meter depth (`P000/P001/P003` train vs held-out `P004` val).
- **Curated starter_206** (Wikimedia: 74 permissive + 142 `CC BY-SA 4.0`; keep `ATTRIBUTION.md` if redistributing dataset).
- **Strictly excluded:** `UAVid-2020` (`CC BY-NC-SA 4.0`, non-commercial only).

Source code & notebooks: https://github.com/Moozz94/Surface-Guard-Drone-DIDMI
"""


def main() -> None:
    ap = argparse.ArgumentParser(description="Package DIDMI Surface Guard v2 release for download & HF Hub")
    ap.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    ap.add_argument("--dist-dir", type=Path, default=DEFAULT_DIST_DIR)
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument("--build-zip", action="store_true", help="Create gitignored dist/didmi-surface-guard-v2-bundle.zip")
    ap.add_argument("--upload", action="store_true", help="Upload Model Card, manifest, quickstart & assets to HF Hub")
    args = ap.parse_args()

    rep_p = args.models_dir / "v2-final-decision" / "benchmark_report.json"
    lbl_p = args.models_dir / "v2-final-vision" / "labels.json"
    assert rep_p.exists() and lbl_p.exists(), f"Missing v2 artifacts under {args.models_dir}"
    rep = json.loads(rep_p.read_text(encoding="utf-8"))

    stage = args.dist_dir / "hf_release"
    if stage.exists():
        shutil.rmtree(stage)
    (stage / "assets").mkdir(parents=True, exist_ok=True)

    # Copy wireframe & sci-fi blueprint diagrams (PNG + JPG)
    img_dir = _ROOT / "docs" / "images"
    copied_imgs = []
    for p in sorted(list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpg"))):
        shutil.copy2(p, stage / "assets" / p.name)
        copied_imgs.append(p.name)

    # Write Model Card & standalone quickstart
    (stage / "README.md").write_text(build_model_card(rep), encoding="utf-8")
    (stage / "hf_quickstart.py").write_text(HF_QUICKSTART_CODE, encoding="utf-8")

    # Build SHA256 release manifest covering active v2 artifacts
    files_meta = {}
    for rel in (
        "v2-final-vision/surface_guard_vision_fp32.onnx",
        "v2-final-vision/labels.json",
        "v2-final-decision/smart_mlp_final_int8.npz",
        "v2-final-decision/smart_mlp_final_fp32.npz",
        "v2-final-decision/benchmark_report.json",
    ):
        fp = args.models_dir / rel
        files_meta[rel] = {"bytes": fp.stat().st_size, "sha256": _sha256(fp)}

    manifest = {
        "package": "didmi-surface-guard-v2",
        "hf_repo_id": args.repo_id,
        "github_repo": "https://github.com/Moozz94/Surface-Guard-Drone-DIDMI",
        "frame_convention": "ENU / FLU (SI units: m, s, rad, rad/s)",
        "active_vision": "v2-final-vision/surface_guard_vision_fp32.onnx",
        "active_decision": "v2-final-decision/smart_mlp_final_int8.npz",
        "vision_temperature": rep["vision_results"]["efficientnet_b0"]["temperature"],
        "mlp_temperature": rep["mlp_temperature"],
        "mlp_land_ok_conf_floor": rep["mlp_land_ok_conf_floor"],
        "excluded_datasets": rep["excluded"],
        "files": files_meta,
        "assets": copied_imgs,
    }
    (stage / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Staged HF release metadata -> {stage} ({len(copied_imgs)} wireframe PNGs)")

    if args.build_zip:
        zip_p = args.dist_dir / "didmi-surface-guard-v2-bundle.zip"
        with zipfile.ZipFile(zip_p, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for item in ("README.md", "hf_quickstart.py", "release_manifest.json"):
                z.write(stage / item, arcname=item)
            for img_name in copied_imgs:
                z.write(stage / "assets" / img_name, arcname=f"assets/{img_name}")
            for rel in files_meta:
                z.write(args.models_dir / rel, arcname=rel)
        print(f"Built downloadable bundle -> {zip_p} ({zip_p.stat().st_size / 1e6:.2f} MB)")

    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="model",
            folder_path=str(stage),
            path_in_repo=".",
            commit_message="docs: add v2 model card, release_manifest, hf_quickstart, and wireframe diagrams",
        )
        print(f"Uploaded HF Model Card + assets + quickstart -> https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
