# DIDMI Surface Guard

Standalone, lightweight Python module for **multi-stage drone landing surface verification**, **solid wood branch vs. loose canopy detection**, **per-1% battery & Return-to-Home (RTH) tracking**, **non-negotiable safety vetoes**, and a **locked 2-stage zero-LLM AI pipeline** (`EfficientNet-B0` FP32 ONNX + `6.1 KB` pure-NumPy INT8 `SmartDecisionMLP`).

- **Coordinate frame:** **ENU (East-North-Up) / FLU (Forward-Left-Up)** (`+z` UP, `vz > 0` climbs, `yaw_rate > 0` CCW), SI units internally (`m`, `s`, `rad`, `rad/s`).
- **Safety contract:** Raw ML outputs **never** drive motors directly. `water_physics.apply_safety_veto()`, manual Head-Unit `NO_FLY_ZONE` / `NO_LAND_ZONE` checks, `SurfaceDetector._find_solid_wood_branch()` ridge checks, watchdog timeouts, and pilot override always remain authoritative outer gates.

---

## Quickstart

```bash
# 1. Local setup & verification (zero PyTorch required on edge / CPU)
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe demo_runner.py
.venv\Scripts\python.exe sim/closed_loop_sim.py
```

```python
# 2. Load the locked v2 production model pair (auto-picks models/final-v2/ -> models/t4-v1/)
from flight_loop_hook import SurfaceGuardModule
from surface_guard_runtime import load_final_surface_guard_models

advisor, smart_mlp = load_final_surface_guard_models()
guard_mod = SurfaceGuardModule(
    home_xyz=mission.start_xyz,
    advisor_fn=advisor.predict if advisor else None,
    smart_decision_model=smart_mlp,
)

decision, hud_frame = guard_mod.step(
    dt=dt,
    drone_xyz=drone_pos,
    capture_fn=lambda: (rgb_patch, depth_patch, nir_patch),
    imu_accel_norm=imu_accel_norm,
    frame_dt_s=frame_dt_s,          # Enables 4-frame propwash ripple FFT
    meters_per_px=meters_per_px,
    in_no_land_zone=map_q.in_no_land_zone,
    in_no_fly_zone=map_q.in_no_fly_zone,
)
```

---

## How the Drone Senses (`2D Wireframe`)

![Safe Flat Ground Touchdown Blueprint](docs/images/06_blueprint_safe_land.jpg)
![DIDMI Surface Guard 2D Sensor Sensing Wireframe](docs/images/01_drone_sensor_wireframe.png)

Every landing check fuses **4 sensor cues + flight state** into a normalized 22-element `float32` feature vector (`smart_decision_model.py`):
- **RGB nadir patch (`224×224 uint8`)** → calibrated 7-class probabilities (`GLASS_GLARE`, `LOOSE_CANOPY`, `MUD_SWAMP`, `SAFE_LAND`, `SINKHOLE`, `SOLID_BRANCH`, `WATER`) + top confidence + entropy.
- **Depth / rangefinder geometry** → `depth_dropout_ratio`, `depth_porosity_ratio`, `depth_std_m`, `slope_deg`, and `sharpness_var` (Laplacian variance).
- **NIR / `NDWI_lite` spectral cue** → catches water/wet dark mud even when RGB looks flat.
- **4-frame burst + propwash ripple FFT** → detects gravity-capillary ripples induced on still mirror water before contact.
- **Battery, RTH & manual keep-out state** → `battery_pct`, `rth_margin_pct`, `rth_possible`, `critical <= 3%`, `in_no_land_zone`, `in_no_fly_zone`.
- **IMU contact norm (`||accel||`)** → confirms touchdown / perch contact before `CUT_MOTORS_DISARM`.

---

## 3-Stage Progressive Verification & Safety Veto

![3-Stage Progressive Verification & Propwash Test](docs/images/02_3stage_descent_verification.png)

1. **Stage 1 (Macro Screen):** Fast RGB + NIR + depth dropout & flatness screen rejects obvious water, steep slopes, and glare at cruise/high altitude.
2. **Stage 2 (Intensive Hover Check):** Detects sinkhole concavity, specular glass glare, wet mud/swamp, and porous leafy canopies (`LOOSE_CANOPY`). Rejects continuous brown sloped hillsides as `UNSAFE_ROUGH`.
3. **Stage 3 (Pre-Touchdown Solidity & Propwash Test):** Runs 4-frame raw flicker/jitter analysis and gravity-capillary FFT ripple detection **before** touchdown, triggering automatic `WAVE_OFF_CLIMB` and blacklisting the coordinate into `mission_hazards_overlay.jsonl`.
4. **Water-Before-Sharpness Ordering:** Calm mirror water has Laplacian sharpness near `0`; the water/ripple/low-NIR veto **always runs before** the sharpness gate so mirror water is never misclassified as `ESCALATE_UNCERTAIN`.
5. **Per-1% Battery & RTH Backtracking:** Keeps `home_xyz` pinned (never evicted from the 12-spot deque), backtracks `path_memory` breadcrumbs on RTH, triggers rescans on each 1% battery drop, diverts to `SAFE_LAND` with pilot pickup warning if `rth_margin <= 0%`, and allows emergency `SOLID_BRANCH` perch only at `<= 3%` battery.

### Surface Sensing Situations (Sci-Fi Blueprints)

| Still Mirror Water + Propwash Ripple (`ABORT_WATER`) | Loose Canopy vs. Solid Wood Branch (`REJECT` / `PERCH OK`) |
| :---: | :---: |
| ![Still Mirror Water Propwash Ripple Abort Blueprint](docs/images/07_blueprint_water_ripple_abort.jpg) | ![Loose Canopy vs Solid Branch Blueprint](docs/images/08_blueprint_canopy_vs_branch.jpg) |

| Sinkhole Concavity & Glass Glare (`REJECT`) | RTH Breadcrumbs, NFZ Keep-Out & NLZ (`DIVERT_PICKUP`) |
| :---: | :---: |
| ![Sinkhole and Glass Glare Blueprint](docs/images/09_blueprint_sinkhole_glare_hazards.jpg) | ![RTH Breadcrumbs NFZ NLZ Tactical Blueprint](docs/images/10_blueprint_rth_nfz_navigation.jpg) |

---

## Added in `v1.0.1`: Warning System & Manual NFZ / NLZ Wiring

| 7-Tier Warning System, `EventGate` & Operator HUD | Head-Unit Manual NFZ / NLZ Closed-Loop Guard |
| :---: | :---: |
| ![Warning System 7-Tier Escalation Blueprint](docs/images/11_blueprint_warning_alert_system.jpg) | ![Manual NFZ and NLZ Guard Closed-Loop Blueprint](docs/images/12_blueprint_manual_nfz_nlz_cli.jpg) |

- **Warning & Alert System (`contracts.py`, `battery_rth_guard.py`, `ui_hud.py`, `world_state.py`):** 7 escalating `AlertLevel` tiers (`NOMINAL` → `PREDICTION_UNCERTAIN` → `LOW_BATTERY_WARN` → `RTH_ACTIVE` → `SAFE_LAND_DIVERT` → `CRITICAL_PERCH_SEARCH` → `TERMINAL_PERCH`), deduplicated `HazardZoneRecord` logging (`export_hazard_zones_jsonl()`), pilot-pickup warnings when `rth_margin <= 0%`, `EventGate` edge-triggered telemetry/reasoning packets, and OpenCV + CLI HUD readouts.
- **Head-Unit Manual NFZ / NLZ Manager & Closed-Loop Enforcement (`head_unit_zones.py`, `offline_map_prior.py`, `sim/closed_loop_sim.py`):**
  - Manage zones with `python head_unit_zones.py add-nfz / add-nlz / list / remove` (persists to `runs/head_manual_zones.jsonl`).
  - `sim/closed_loop_sim.py` now loads `--zones-file` (default `runs/head_manual_zones.jsonl`) and runs Scenario 4 (`manual_nfz_nlz_guard`) through `SurfaceGuardModule.step()` → `LandingHead.predict()` → `SafetyArbiter.arbitrate()`, verifying NLZ blocks descent (`vz >= 0.0`, fly-over ok) and NFZ triggers `ARBITER_NFZ_KEEP_OUT` repulsion (`tower_1` escaped in 5 steps).

---

## Locked 2-Stage Architecture (Zero-LLM Hot Path)

![Locked 2-Stage Zero-LLM Architecture & Outer Safety Gates](docs/images/04_model_and_safety_architecture.png)

| Stage | Locked Artifact | Format & Size | Latency (Colab CPU) | Role |
|---|---|---|---|---|
| **Stage 1: Vision** | `efficientnet_b0` | `surface_guard_vision_fp32.onnx` (**16.04 MB**, `T=0.95`) | **19.71 ms/img** | Calibrated 7-class RGB probabilities (`max_diff=0.00000` vs PyTorch) |
| **Stage 2: Decision** | `SmartDecisionMLP` (`22→64→32→7`) | `smart_mlp_final_int8.npz` (**6.1 KB**, `T=1.15`, `floor=0.78`) | **59.7 µs** | Pure-NumPy 7-action classifier (`LAND_OK`, `EMERGENCY_PERCH`, `DIVERT_PICKUP`, `ABORT_WATER`, `HOLD`, `REJECT_HAZARD`, `ESCALATE_UNCERTAIN`) |
| **Stage 3 (Deferred)** | `Qwen3-0.6B / 1.7B` | Future main-DIDMI async | 0.2–2 Hz | Only wakes on `ESCALATE_UNCERTAIN` / novel `WorldState` JSON |

- Deterministic `LandingHead` (`heads/landing_head.py`) allows `SmartDecisionMLP` to **only veto or downgrade** — it can never upgrade an unsafe surface or bypass NFZ/NLZ, ripple, depth, or battery rules.
- `SafetyArbiter` (`arbiter/safety_arbiter.py`) enforces priority: `Disarm > NFZ keep-out > Guard override > High-urgency TTC avoidance > Nominal guidance`, clamped to `MovabilityEnvelope`.
- Legacy 16-feature `decision_model.py` is deprecated on the hot path and kept only for backwards compatibility with older unit tests.

---

## Training Data & How It Was Trained

![Training Data Pipeline & License-Clean Split Strategy](docs/images/03_training_data_pipeline.png)

### License-Clean Dataset Inventory

| Source | License | Role & Split Strategy |
|---|---|---|
| **Curated `starter_206`** | 74 permissive + 142 `CC BY-SA 4.0` (Wikimedia) | All 7 classes (especially rare `GLASS_GLARE`, `SINKHOLE`, `SOLID_BRANCH`, `MUD_SWAMP`); honors `manifest.csv` split (`161 train / 45 val`) |
| **FloodNet v1.0** (`torchgeo/floodnet`) | `CDLA-Permissive-1.0` | 398 real UAV mask/image pairs (`purity >= 88%`, `<= 4` crops/img; `3/5/8→WATER`, `4/9→SAFE_LAND`, `6→LOOSE_CANOPY`); **deterministic MD5 image-ID 80/20 split** |
| **TartanAir V2** (`theairlabcmu/tartanair2`) | `CC BY 4.0` (data) / `MIT` (toolkit) | 7,234 nadir RGB + float32 meter Depth frames paired by `(traj, stem)`; **trajectory split** (`P000/P001/P003` train vs held-out `P004` val, `n=384`) |
| **Adversarial Trap Suite** | Synthetic / rule-grounded | Canopy/water/mud/glass/sinkhole fooling RGB, calm mirror water, `<= 3%` batt over canopy/branch, RTH loss, manual NFZ/NLZ, blur |
| **`UAVid-2020`** | `CC BY-NC-SA 4.0` | **EXCLUDED** — never mixed into training runs |

> **Honesty Note:** Depth/NIR/ripple pairings for `starter_206` and the trap suite are **`ASSUMED/SYNTHETIC`** for pipeline training. Replace them before hardware flight using `--real-pairs-npz` in `training/train_smart_decision_model.py` (or `REAL_PAIRS_NPZ` in Cell 6 of the notebooks) with real simulator (`pybullet_surface_pairs.npz`) or props-off flight-log pairs.

### Reproduce Training (Colab T4 or Kaggle T4 x2)
- **Google Colab T4:** [training/colab_t4_surface_guard_training.ipynb](training/colab_t4_surface_guard_training.ipynb) (`https://colab.research.google.com/github/Moozz94/Surface-Guard-Drone-DIDMI/blob/main/training/colab_t4_surface_guard_training.ipynb`)
- **Kaggle T4 x2 Fallback (30 hrs/wk free):** [training/kaggle_t4_surface_guard_training.ipynb](training/kaggle_t4_surface_guard_training.ipynb) (raw zips stay in `/tmp/didmi_t4`, `floodnet.zip` auto-deleted after crop extraction, ~20 MB exports mirrored to `/kaggle/working/didmi_exports/`)
- Both notebooks accept either `HF_TOKEN` or `HF_Token` in Secrets, keep `EXPORT_STATIC_INT8 = False` by default (FP32 ONNX locked), and upload directly to `SamuelMoozz/didmi-surface-guard-models` under `v2-final-vision/` and `v2-final-decision/`.

---

## v1 → v2 Tesla T4 Benchmark Results

![v1 to v2 Tesla T4 Benchmark & Safety Verification](docs/images/05_v2_benchmark_wireframe.png)

| Stage / Metric | v1 (`v1-t4-*`) | **v2 (`v2-final-*`)** |
|---|---:|---:|
| Vision `efficientnet_b0` FP32 `val_acc` / `macro_f1` | `0.7111` / `0.7392` *(45-img starter val)* | **`0.8828` / `0.8070`** *(MD5 FloodNet + starter val)* |
| Vision `false_safe` rate | `3/37` (`8.1%`) | **`8/151` (`5.3%`)** |
| Vision Static INT8 QDQ | `0.4222` acc, `11` FS (rejected) | `0.5481` acc, `52` FS (rejected — FP32 stays active) |
| `SmartDecisionMLP` INT8 combined floored acc / F1 | `0.9681` / `0.9646` | **`0.9746` / `0.9695`** |
| `SmartDecisionMLP` **`fs_hard_hazard`** | **`0`** | **`0`** |
| `SmartDecisionMLP` `ESCALATE → LAND_OK` leaks | `20` | **`7` (-65%)** |
| `P004` / `wiki_val` / `traps_val` accuracy | `0.945` / `0.917` / `1.000` | `0.943` / **`0.941`** / **`1.000`** |
| `SmartDecisionMLP` INT8 drop vs FP32 / ECE | `0.0000` / `0.0137` | **`0.0000` / `0.0128`** (`diff=7.45e-7`) |

- **Local verification:** `pytest -v` → **30 passed**, `sim/closed_loop_sim.py` → **all 4 closed-loop scenarios passed**.

---

## Download & Use Directly From Hugging Face (Packaging)

Trained weights and large datasets live on **Hugging Face Hub**, never in Git:
- **Models:** `SamuelMoozz/didmi-surface-guard-models` (`v2-final-vision/`, `v2-final-decision/`, `hf_quickstart.py`, `release_manifest.json`, Model Card)
- **Starter Dataset:** `SamuelMoozz/didmi-surface-guard-starter`
- **Full packaging & Public/Private license guide:** [docs/HF_PACKAGING.md](docs/HF_PACKAGING.md)

```bash
# Direct download & run (no Git clone needed; set HF_TOKEN if repo is private)
pip install huggingface_hub onnxruntime numpy Pillow
python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='SamuelMoozz/didmi-surface-guard-models',
    repo_type='model',
    allow_patterns=['v2-final-vision/*', 'v2-final-decision/*', 'hf_quickstart.py'],
    local_dir='models/final-v2',
)
"
python models/final-v2/hf_quickstart.py
```

```bash
# Rebuild downloadable zip bundle + upload updated Model Card & wireframe assets to HF
python training/package_hf_release.py --build-zip --upload
```

> **Visibility Note:** Keep Hugging Face repos **Private** until you finish license attribution checks (`ATTRIBUTION.md` for `CC BY 4.0` / `CC BY-SA 4.0`; `UAVid-2020` stays strictly excluded). Flip **Settings → Public** on HF only when ready to share publicly without `HF_TOKEN`.

---

## Repository Map

| Path | Purpose |
|---|---|
| `surface_guard_runtime.py` | Canonical `load_final_surface_guard_models()` loader (`models/final-v2/` → `models/t4-v1/`) |
| `smart_decision_model.py` | Zero-dep pure-NumPy 22-feature, 7-action `SmartDecisionMLP` (FP32/INT8) & GBDT |
| `flight_loop_hook.py` | `SurfaceGuardModule` flight-loop plug-in |
| `surface_detector.py`, `water_physics.py` | 3-stage detector, ripple FFT, sharpness gate, non-negotiable veto |
| `battery_rth_guard.py`, `offline_map_prior.py`, `head_unit_zones.py` | Per-1% battery, RTH backtracking, DEM prior, manual NFZ/NLZ |
| `heads/`, `arbiter/safety_arbiter.py` | Phase 5A split micro-heads & deterministic ENU/FLU safety arbiter |
| `training/colab_t4_surface_guard_training.ipynb` | Locked v2 Colab T4 training notebook |
| `training/kaggle_t4_surface_guard_training.ipynb` | Locked v2 Kaggle T4 x2 fallback notebook |
| `training/package_hf_release.py` | Builds release bundle zip, SHA256 manifest, Model Card & uploads to HF |
| `docs/generate_wireframe_diagrams.py`, `docs/images/` | Reproducible 2D wireframe diagram generator & 5 PNG assets |
| `docs/HF_PACKAGING.md` | Model & dataset packaging + license guide for Hugging Face |
| `sim/closed_loop_sim.py`, `tests/` | 4-scenario closed-loop CPU sim (incl. manual NFZ/NLZ) & 30-test verification suite |
