# Hugging Face Packaging & Distribution Guide (DIDMI Surface Guard v2)

Keep **GitHub** (`Moozz94/Surface-Guard-Drone-DIDMI`) strictly for **code, notebooks, docs, and wireframe diagrams** — never commit raw datasets or binary weights (`*.onnx`, `*.npz`, `*.pt`, `*.zip`). Host all downloadable models and training datasets on **Hugging Face Hub**.

---

## 1. Two Separate Hugging Face Repos (Recommended Structure)

| Repo Type | Repo ID | What Goes Inside | Size |
|---|---|---|---|
| **Model Repo** | `SamuelMoozz/didmi-surface-guard-models` | `v2-final-vision/` (`fp32.onnx`, `labels.json`), `v2-final-decision/` (`smart_mlp_final_int8.npz`, `fp32.npz`, `benchmark_report.json`), `README.md` (Model Card), `hf_quickstart.py`, `release_manifest.json` (SHA256), `assets/*.png` | ~22 MB *(+ optional archived `v1-t4-*`)* |
| **Dataset Repo** | `SamuelMoozz/didmi-surface-guard-starter` *(or new `didmi-surface-guard-training-v2`)* | `README.md` (Dataset Card), `manifest.csv` (`class,local_path,license,license_tier,split`), `ATTRIBUTION.md`, curated 7-class image folders, optional `processed/smart_decision_features.npz` | ~22 MB *(starter)* / ~200 MB–1 GB *(with pre-cropped FloodNet + TartanAir feature NPZ)* |

> **Why keep Model & Dataset separate?** Someone who just wants to fly/test Surface Guard downloads only **~16.05 MB** (`surface_guard_vision_fp32.onnx` + `labels.json` + `smart_mlp_final_int8.npz`) instead of pulling gigabytes of training images.

---

## 2. How to Package the Trained AI Model (Already Automated)

Run:
```bash
python training/package_hf_release.py --build-zip --upload
```

This creates:
1. **Gitignored downloadable release zip** → `dist/didmi-surface-guard-v2-bundle.zip` (weights + `labels.json` + `hf_quickstart.py` + `release_manifest.json` + `README.md` + 5 wireframe PNGs). Attach this zip to a **GitHub Release** if you want a 1-click browser download too.
2. **Hugging Face Model Hub release** → uploads `README.md` (Model Card), `hf_quickstart.py`, `release_manifest.json` (SHA256 checksums), and `assets/*.png` alongside the already-uploaded `v2-final-vision/` and `v2-final-decision/`.

### How Anyone Uses the Trained Model Directly From Hugging Face

```bash
pip install huggingface_hub onnxruntime numpy Pillow
python hf_quickstart.py
```

Or in their own drone Python script (no need to clone the whole Git repo):
```python
from huggingface_hub import hf_hub_download

vis_onnx = hf_hub_download("SamuelMoozz/didmi-surface-guard-models", "v2-final-vision/surface_guard_vision_fp32.onnx")
vis_lbl  = hf_hub_download("SamuelMoozz/didmi-surface-guard-models", "v2-final-vision/labels.json")
mlp_npz  = hf_hub_download("SamuelMoozz/didmi-surface-guard-models", "v2-final-decision/smart_mlp_final_int8.npz")
```

*(If the repo is **Private**, pass `token=os.environ["HF_TOKEN"]`. If switched to **Public**, no token is needed.)*

---

## 3. How to Package the Training Data for Download

Do **not** re-upload 17+ GB raw FloodNet/TartanAir zips if users can pull them straight from their official HF repos (`torchgeo/floodnet`, `theairlabcmu/tartanair2`). Instead, package a **compact, reproducible dataset repo**:

```text
didmi-surface-guard-training-v2/
├── README.md                         # Dataset Card (schema, splits, licenses, class counts)
├── ATTRIBUTION.md                    # Required author/license credits (CC BY 4.0 / CC BY-SA 4.0)
├── manifest.csv                      # class, local_path, source, license, license_tier, split
├── images/
│   ├── GLASS_GLARE/
│   ├── LOOSE_CANOPY/
│   ├── MUD_SWAMP/
│   ├── SAFE_LAND/
│   ├── SINKHOLE/
│   ├── SOLID_BRANCH/
│   └── WATER/
└── features/
    └── smart_decision_v1_features.npz  # Optional pre-extracted 22-dim splits (384 KB)
```

Upload with:
```python
from huggingface_hub import HfApi
api = HfApi()
repo = "SamuelMoozz/didmi-surface-guard-training-v2"
api.create_repo(repo_id=repo, repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(repo_id=repo, repo_type="dataset", folder_path="path/to/clean_dataset", path_in_repo=".")
```

*(For even cleaner HF Viewer browsing later, optionally convert `images/` + `manifest.csv` into **Parquet shards** via `datasets.Dataset.from_dict(...).push_to_hub(repo, private=True)`.)*

---

## 4. License Checklist Before Flipping Any HF Repo From Private → Public

| Dataset | License | Public Redistribution OK? |
|---|---|---|
| **FloodNet v1.0** | `CDLA-Permissive-1.0` | **Yes** (cite FloodNet paper) |
| **TartanAir V2** | `CC BY 4.0` (data) / `MIT` (toolkit) | **Yes** (include attribution) |
| **starter_206 (Wikimedia)** | 74 permissive + 142 `CC BY-SA 4.0` | Only with `ATTRIBUTION.md` & matching SA license (or filter `license_tier == "permissive"`) |
| **AeroScapes** *(optional)* | `CC BY-SA 4.0` | Only with attribution & SA |
| **OpenEarthMap** *(unused)* | Mixed upstream tiles | **No** until per-region tile licenses audited |
| **UAVid-2020** *(excluded)* | `CC BY-NC-SA 4.0` | **NO — never mix into commercial models or public commercial bundles** |

Keep both HF repos **Private** until you finish your final license review, then flip **Settings → Change visibility → Public** if you want anyone to download without `HF_TOKEN`.
