# Surface Guard — Training, Hugging Face, Colab & Flight-Pattern Guide

Practical instructions for turning the datasets in `data/raw/` into a small edge-friendly **Surface Guard** safe-landing model (target: **Raspberry Pi + HAT** or equivalent SBC), keeping commercial vs. non-commercial licenses clean and respecting flight-safety guardrails.

> **Flight Safety First:** An RGB classifier alone **cannot** clear a landing zone. Treat Surface Guard as an **advisory / veto input** fused with depth/rangefinder slope & clearance checks, geofencing, and pilot override. Default to **`HOLD / ABORT / UNKNOWN`** on boot, low confidence, stale frames, or timeout. Follow **Sim → Props-off Bench → Tethered/Controlled Flight**.

---

## 1. Keep Datasets License-Clean Before Uploading

| Folder | Commercial-OK? | Safe to Upload to **Public** HF Repo? |
|--------|----------------|---------------------------------------|
| `data/raw/commercial/floodnet/floodnet.zip` (`CDLA-Permissive-1.0`) | **Yes** | Yes (cite FloodNet paper) |
| `data/raw/commercial/tartanair_v2/` (`CC BY 4.0`) | **Yes** (w/ attribution) | Yes (attribution required) |
| `data/raw/commercial/aeroscapes/` (`CC BY-SA 4.0`) | Allowed w/ attribution & SA on dataset derivatives | Only under `CC BY-SA 4.0` w/ attribution |
| `data/raw/didmi-surface-guard-curated.zip` (74 permissive + 142 `CC BY-SA`) | Filter `license_tier == "permissive"` if avoiding SA | Only w/ `ATTRIBUTION.md` & matching SA license |
| `data/raw/verify_source_license/OpenEarthMap.zip` | Verify upstream source tiles | **No** — keep private until tile licenses audited |
| `data/raw/non_commercial_research_only/UAVid-2020/` (`CC BY-NC-SA 4.0`) | **No (research only)** | **No** — keep strictly off commercial training runs |
| Semantic Drone Dataset (TU Graz) | **No (no redistribution)** | **Never upload/redistribute** |

Use a **private** Hugging Face repo while developing commercially.

---

## 2. Host & Load Training Data on Hugging Face Hub

### 2.1 Upload your curated dataset folder (from your PC)

Create a **private** dataset repo on https://huggingface.co (e.g., `<your-user>/didmi-surface-guard-starter`), then push only clean training splits (do **not** commit raw zips into GitHub):

```powershell
# Use a fine-grained HF Write token (never commit tokens to git)
uv run --no-project --with huggingface_hub python -c "
from huggingface_hub import HfApi
api = HfApi()
repo = '<your-user>/didmi-surface-guard-starter'
api.create_repo(repo_id=repo, repo_type='dataset', private=True, exist_ok=True)
api.upload_folder(
    repo_id=repo,
    repo_type='dataset',
    folder_path=r'g:\office\Moozz\DIDMI\data\raw\didmi_surface_guard_curated',
    path_in_repo='.',
)
print('Uploaded to', repo)
"
```

### 2.2 Alternative: Load directly in Colab without uploading 20+ GB

Pull straight from the verified public Hugging Face repos we already used locally:
- **AeroScapes** (`CC BY-SA 4.0`): `dronefreak/Aeroscapes` (0.74 GiB, YOLO `data.yaml` ready)
- **FloodNet** (`CDLA-Permissive-1.0`): `torchgeo/floodnet` (`floodnet.zip`, 11.95 GiB)
- **TartanAir V2** (`CC BY 4.0`): `theairlabcmu/tartanair2` (`TerrainBlending/Data_easy/*_lcam_bottom.zip`, 5.13 GiB)
- **Your private starter set**: `<your-user>/didmi-surface-guard-starter` (set `HF_TOKEN` in **Colab Secrets** 🔑)

---

## 3. Train a Small Model on Google Colab (Free T4 GPU)

Open https://colab.research.google.com → **Runtime → Change runtime type → T4 GPU**.
Add `HF_TOKEN` under **Secrets** (key icon, left sidebar) if using a private HF repo.

### Cell 1 — Install minimal dependencies

```python
!pip -q install torch torchvision timm huggingface_hub datasets onnx onnxruntime
```

### Cell 2 — Pull your dataset from Hugging Face (or mount Google Drive)

```python
from google.colab import userdata
from huggingface_hub import snapshot_download
from pathlib import Path

# Option A: Private HF repo (recommended — fast, reproducible)
data_dir = Path(snapshot_download(
    repo_id="<your-user>/didmi-surface-guard-starter",
    repo_type="dataset",
    token=userdata.get("HF_TOKEN"),
    local_dir="/content/surface_guard_data",
))

# Option B: Direct upload / Drive zip (if you uploaded didmi-surface-guard-curated.zip)
# from google.colab import drive; drive.mount('/content/drive')
# !unzip -q "/content/drive/MyDrive/didmi-surface-guard-curated.zip" -d /content/surface_guard_data
```

### Cell 3 — Train a compact 7-class classifier (`MobileNetV3-Small`)

Create a clean **train/val split** (80/20 stratified by class — never validate on training frames; when using flight videos or TartanAir trajectories, split by **flight/sequence ID**, not random frame!).

```python
import random, shutil
from pathlib import Path
import torch, timm
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

random.seed(42)
src = Path("/content/surface_guard_data")
split_root = Path("/content/split")
classes = sorted(d.name for d in src.iterdir() if d.is_dir() and not d.name.startswith("."))

for c in classes:
    imgs = sorted((src / c).glob("*.jpg"))
    random.shuffle(imgs)
    cut = max(1, int(0.8 * len(imgs)))
    for part, items in [("train", imgs[:cut]), ("val", imgs[cut:])]:
        out = split_root / part / c
        out.mkdir(parents=True, exist_ok=True)
        for p in items:
            shutil.copy2(p, out / p.name)

tf_train = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),  # valid for nadir top-down views
    transforms.ColorJitter(brightness=0.3, contrast=0.25, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
tf_val = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(split_root / "train", tf_train)
val_ds = datasets.ImageFolder(split_root / "val", tf_val)
train_dl = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=2)
val_dl = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=2)

# Balance rare classes (e.g., GLASS_GLARE, LOOSE_CANOPY)
counts = torch.bincount(torch.tensor(train_ds.targets)).float()
weights = (counts.sum() / (len(counts) * counts)).to("cuda")

model = timm.create_model("mobilenetv3_small_100", pretrained=True, num_classes=len(classes)).to("cuda")
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
loss_fn = nn.CrossEntropyLoss(weight=weights)

for epoch in range(25):
    model.train()
    for x, y in train_dl:
        x, y = x.to("cuda"), y.to("cuda")
        opt.zero_grad(); loss_fn(model(x), y).backward(); opt.step()
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_dl:
            x, y = x.to("cuda"), y.to("cuda")
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    print(f"epoch {epoch+1:02d} | val_acc={correct/max(1,total):.3f}")

print("Classes:", train_ds.classes)
```

> **For semantic segmentation (FloodNet / AeroScapes / TartanAir V2):** use `segmentation-models-pytorch` (`Unet(encoder_name="mobilenet_v2", ...)`) or Ultralytics YOLO semantic segmentation with `data.yaml` (already included in `data/raw/commercial/aeroscapes/data.yaml`). Start with **`256×256` or `320×320`** inputs so Raspberry Pi CPU/HAT latency stays fast.

### Cell 4 — Export compact ONNX (+ download to PC, keep weights out of git)

```python
model.eval().cpu()
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, dummy, "/content/surface_guard_mobilenetv3.onnx",
    input_names=["rgb"], output_names=["logits"],
    dynamic_axes={"rgb": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
)
# Also inspect/quantize later via onnxruntime INT8 dynamic/static PTQ
# (Note: avoid third_party/LittleBit for CNN shipping — CC BY-NC 4.0 & LLM-focused.)
from google.colab import files
files.download("/content/surface_guard_mobilenetv3.onnx")
```

Also push checkpoints/metadata to a **private HF model repo** (or GitHub Releases / cloud storage) instead of committing `*.onnx`/`*.pt` into git.

---

## 4. Free / Educational Tools Worth Using

| Tool | Best Use for Surface Guard | Notes / Caveats |
|------|----------------------------|-----------------|
| **Google Colab** | Free T4 GPU training + quick ONNX export | Session timeouts (~idle/cap); save checkpoints to Drive or private HF repo |
| **Kaggle Notebooks** | Free weekly GPU quota + direct access to `Drone Safe Landing Segmentation` (`alihanozturk`, `CC BY 4.0`) | Enable GPU accelerator; keep notebooks private for commercial work |
| **Hugging Face Hub + Spaces** | Private dataset/model versioning + quick browser demo (Gradio) | Free private repos; watch licensing before making public |
| **Roboflow Universe / Annotate** | Labeling niche classes (`GLASS_GLARE`, `SINKHOLE`, `SOLID_BRANCH`) + augmentation/export | Verify per-project license badges; free tier may default workspaces public — check privacy settings before uploading proprietary flight data |
| **CVAT** (open source, self-hosted) | Private pixel/bbox annotation on your own drone frames | Keeps proprietary imagery completely local |
| **MuJoCo / PyBullet (`didmi-v1-sim`)** | Synthetic nadir RGB + Depth + surface normals + controlled glare/ripples/holes | Exact ground-truth labels; closes real-world gap for `GLASS_GLARE`, `SINKHOLE`, and branch porosity |
| **TensorBoard** (local) / **W&B** (free tier) | Loss curves, confusion matrix, per-class recall (`WATER`/`SINKHOLE`/`MUD_SWAMP` false-safe rate!) | Optimize **zero false-safe predictions** first, not just overall accuracy |
| **Netron** (`netron.app` / local) | Inspect exported ONNX/TFLite shapes, ops, and quantization | Verify `rgb` shape, normalization, and output ordering before deploying |
| **Lightning AI Studios** | Free-tier cloud notebook/IDE with persistent workspace | Useful backup when Colab T4 quota is busy |

---

## 5. Adding the Dataset & Model to Your Flight Pattern

### 5.1 Data-collection flight pattern (for building your real DIDMI dataset)

Collect footage in controlled, authorized areas (props-balanced, geofenced, manual pilot ready):
- **Altitudes (`alt_agl_m`, SI meters):** lawnmower/grid legs + slow vertical descents over each surface class at **`3, 5, 10, 20, 30 m` AGL** (match the descent envelope where Surface Guard decides).
- **Camera angles:** primary **nadir (`-90°` pitch)** plus oblique passes (`-45°` to `-60°`) to catch branches, glare specular spikes, and sinkhole rims.
- **Conditions:** morning/noon/late-afternoon sun (especially for `GLASS_GLARE` and water reflection), wet vs. dry soil, windy vs. calm canopy.
- **Capture schema per frame (`metadata.jsonl`):**
  ```json
  {
    "flight_id": "sg_2026_12_25_01",
    "frame_id": "000142",
    "t_mono_s": 124.518,
    "frame_convention": "TBD (lock NED/FRD or ENU/FLU before flight integration)",
    "alt_agl_m": 10.2,
    "roll_rad": 0.02,
    "pitch_rad": -0.01,
    "yaw_rad": 1.57,
    "gimbal_pitch_rad": -1.5708,
    "image_path": "images/000142.jpg",
    "depth_path": "depth/000142.png",
    "label": "SAFE_LAND",
    "surface_moisture": "dry",
    "split_group": "sg_2026_12_25_01"
  }
  ```
- **Always split train/val/test by `flight_id` (`split_group`)**, never random frames from the same video — otherwise validation accuracy lies by leaking near-identical consecutive frames.
- **Calibration knobs to record per camera:** focal length/FOV, distortion coefficients, lens-to-rangefinder offset/rotation, exposure/auto-WB lock, shutter/motion blur, and image timestamp latency (`latency_offset_s`).

### 5.2 Integrating Surface Guard into the landing decision loop (architecture)

Do **not** wire raw CNN logits directly to motors or flight controller landing commands. Run it as a **bounded, fail-safe veto module**:

```text
[Downward Camera RGB] ──► Preprocess (exact train norm + resize) ──► ONNXRuntime INT8/FP32
                                                                           │
                                                                 [class probs + latency]
                                                                           ▼
[Rangefinder / Depth / LiDAR] ──► Slope & Clearance Check ──► Surface Guard Gate ──► Advisory Verdict
[IMU / Watchdog / Geofence]   ──────────────────────────────►   (fail-safe logic)    (LAND_OK | HOLD | RELOCATE | ABORT)
```

Mandatory safety rules for the gate (per `.agents/rules/drone-engineering.md`):
1. **Fail-safe default:** boot and any exception, missing frame, stale timestamp (`dt_s > max_age_s`), or NaN outputs **`ABORT / HOLD`**.
2. **Temporal smoothing (hysteresis):** require `N` consecutive agreeing frames (e.g., `TODO(measure)` starting at 5 frames) before upgrading from unsafe/hold → `LAND_OK`; drop to `HOLD/ABORT` **immediately** on a single high-confidence hazard (`WATER`, `SINKHOLE`, `GLASS_GLARE`, `MUD_SWAMP`, `SOLID_BRANCH`, `LOOSE_CANOPY`).
3. **Asymmetric confidence threshold:** require **high** calibrated `SAFE_LAND` probability (e.g., `>= TODO(measure)` after temperature scaling on held-out flights), and treat any close runner-up hazard as **`HOLD / RELOCATE`**.
4. **Hard depth/geometry override:** even if RGB says `SAFE_LAND`, reject the patch if depth/rangefinder indicates excessive slope, roughness, obstacle proximity, or missing returns (glass/water often return invalid/noisy depth!).
5. **Test ladder:** offline replay on held-out flight videos (`confusion matrix`, **hazard-as-SAFE rate**, latency on Pi) → **SITL / MuJoCo / PyBullet** closed-loop hover-descend → **props-off bench** live camera + MAVLink/ROS 2 watchdog test → controlled tethered/open-field test with manual override.
