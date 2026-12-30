# DIDMI Surface Guard — Final Single-Model Lock-In & Integration Plan

> **Target Agent:** Antigravity (`agy`)
> **Repository:** `didmi-surface-guard`
> **Status:** Post-T4 Benchmark Lock-In (`v1-t4-vision` + `v1-t4-decision` verified locally, 7/7 live safety checks passed)
> **Objective:** Lock in ONE production Vision model and ONE production Decision model, apply the 3 targeted fixes revealed by the T4 run, remove tournament/legacy bloat from runtime, and prepare the pipeline for real simulator/flight-log data.

---

## 1. Finalized Single-Model Architecture (LOCKED)

Stop running multi-model tournaments in production. Lock Surface Guard to this exact **2-stage zero-LLM hot-path pair**:

| Stage | Finalized Model | Format & Size | CPU Latency | Why Locked |
| :--- | :--- | :--- | :--- | :--- |
| **Stage 1: Vision Specialist** | **`efficientnet_b0`** | `surface_guard_vision_fp32.onnx` (16.04 MB, `T=1.1`) | **21.96 ms/img** | Beat `mobilenetv3_small_100` by **+17.6% macro-F1** (`0.7392` vs `0.5632`) while staying under the 35 ms edge budget. *(Static INT8 optional only after `quant_pre_process`.)* |
| **Stage 2: 7-Action Decision Model** | **`SmartDecisionMLP` (`22→64→32→7`)** | `smart_mlp_t4_int8.npz` (**6.0 KB**, `T=1.05`) | **47.0 µs** | **0 hard-hazard false `LAND_OK`**, `100%` traps, `0.0000` INT8 accuracy drop, **zero ML library dependencies** (pure NumPy), 230× smaller and 20×–58× faster than LightGBM/XGBoost, and trivial to port to C++/Rust. |
| **Stage 3: Async Escalation** | **Qwen3-0.6B / 1.7B** | Deferred (main DIDMI) | Async (0.2–2 Hz) | Only wakes on `ESCALATE_UNCERTAIN` once full DIDMI multi-specialist integration begins. |

---

## 2. Exact Code Changes Needed (From T4 Benchmark Findings)

The T4 run succeeded cleanly and surfaced **3 specific items to fix** before the final training pass:

1. **FloodNet Val Split Bug (`colab_t4_surface_guard_training.ipynb`, Cell 3):**
   * *Finding:* All 398 FloodNet masks lived under `/Train/`, so `has_train_folder` put 100% of FloodNet into `train` and 0 into `val` (`val_acc == starter_val_acc`).
   * *Fix:* Split FloodNet strictly by deterministic image-ID hash (`hashlib.md5(img_id.encode()).digest()[0] % 5 == 0` → `val`, else `train`) so validation measures real drone crops alongside `starter_206`.
2. **EfficientNet-B0 Static INT8 Collapse (`colab_t4_surface_guard_training.ipynb`, Cell 5):**
   * *Finding:* Un-preprocessed `efficientnet_b0` INT8 dropped from `0.7111` → `0.4222` (`11/37` false-safe) because SiLU/Swish and Squeeze-Excite layers need ORT graph preprocessing.
   * *Fix:* Run `onnxruntime.quantization.shape_inference.quant_pre_process()` before `quantize_static()` and restrict quantization to `op_types_to_quantize=["Conv", "MatMul", "Gemm"]` (keeping SiLU/Sigmoid/SE in FP32). Keep the automatic fallback to `fp32.onnx` if INT8 degrades.
3. **Eliminate Remaining 20 `ESCALATE_UNCERTAIN → LAND_OK` Leaks (`colab_t4_surface_guard_training.ipynb`, Cell 7):**
   * *Finding:* `mlp_t4_int8` had **0** hard-hazard false `LAND_OK`, but 20 `ESCALATE_UNCERTAIN` frames on `wiki_val` leaked into `LAND_OK` at `floor=0.65`.
   * *Fix:* Raise the minimum confidence floor search range from `0.65` → **`0.78`** (`np.linspace(0.78, 0.98, 21)`) and apply a `1.35×` class-weight boost to `ACT_ESCALATE` during MLP training.

---

## 3. Mandatory Rules for Antigravity Agent (`agy`)

1. **Execute Phases A → D strictly in order.**
2. **Never wire raw ML logits directly to motors.** `water_physics.apply_safety_veto()`, manual Head-Unit `NO_FLY_ZONE` / `NO_LAND_ZONE` checks, `SurfaceDetector._find_solid_wood_branch()` ridge checks, watchdog timeouts, and pilot override **must remain authoritative outer gates**.
3. **Never commit binary model weights** (`*.onnx`, `*.npz`, `*.pt`, `models/`) to Git. Keep `models/` gitignored and sync final artifacts to `SamuelMoozz/didmi-surface-guard-models` under `v2-final-vision/` and `v2-final-decision/`.
4. **Verify after every code edit:** `python -m py_compile ...`, `pytest -v`, and `python sim/closed_loop_sim.py` must all pass with exit code `0`.

---

## Phase A — Finalize Single-Model Training Notebook (`colab_t4_surface_guard_training.ipynb`)

### Agent Task
Update `colab_t4_surface_guard_training.ipynb` to lock in the single production model pair (`efficientnet_b0` + `SmartDecisionMLP`) and apply the 3 fixes above:

1. **Cell 2:** Set `VISION_ARCHES = ["efficientnet_b0"]` (remove `mobilenetv3_small_100` from the final training run).
2. **Cell 3 (FloodNet image-ID split):** Replace the `has_val_folder / has_train_folder` block with:

```python
import hashlib
# Deterministic 80/20 image-ID split (never leaks crops from the same frame)
part = "val" if (hashlib.md5(img_id.encode("utf-8")).digest()[0] % 5 == 0) else "train"
```

3. **Cell 5 (Pre-processed Static INT8 QDQ):** Replace the `quantize_static(...)` call with:

```python
from onnxruntime.quantization.shape_inference import quant_pre_process

prep_onnx = export_dir / "surface_guard_vision_prep.onnx"
int8_ok = False
try:
    quant_pre_process(str(fp32_onnx), str(prep_onnx), skip_symbolic_shape=False)
    quantize_static(
        model_input=str(prep_onnx),
        model_output=str(int8_onnx),
        calibration_data_reader=SurfaceCalibReader(calib_paths, "rgb"),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv", "MatMul", "Gemm"],
        per_channel=True,
        reduce_range=False,
    )
    int8_ok = True
except Exception as exc:
    print("WARN: Static INT8 QDQ skipped:", exc)
finally:
    if prep_onnx.exists():
        prep_onnx.unlink()
```

4. **Cell 7 (Single Final Decision Model — `SmartDecisionMLP` Only):**
   * Remove `LogisticRegression`, `RandomForest`, `LightGBM`, and `XGBoost` from the final training cell so it trains and exports **only** `smart_mlp_final_fp32.npz` and `smart_mlp_final_int8.npz`.
   * Apply `cw[ACT_ESCALATE] *= 1.35` before creating `nn.CrossEntropyLoss(weight=torch.tensor(cw, device=DEVICE))`.
   * Sweep the confidence floor over `np.linspace(0.78, 0.98, 21)` instead of `0.65..0.99`.
5. **Cell 8:** Upload final artifacts to `SamuelMoozz/didmi-surface-guard-models` under `v2-final-vision/` and `v2-final-decision/`.
6. Run `ast.parse` on all code cells in `colab_t4_surface_guard_training.ipynb` to confirm zero syntax errors.

---

## Phase B — Production Runtime Lock-In & Cleanup

### Agent Task

1. **Create a single canonical model loader (`surface_guard_runtime.py`):**
   Add a clean factory helper so the drone runtime, `demo_runner.py`, and `sim/closed_loop_sim.py` load the finalized model pair from one place (defaulting to `models/t4-v1/v1-t4-vision/surface_guard_vision_fp32.onnx` + `models/t4-v1/v1-t4-decision/smart_mlp_t4_int8.npz`, and automatically preferring `models/final-v2/` if present):

```python
"""Canonical loader for the finalized DIDMI Surface Guard single-model stack."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

from smart_decision_model import SmartDecisionMLP
from training.onnx_advisor import ONNXSurfaceAdvisor

DEFAULT_SEARCH_ROOTS = (
    (Path("models/final-v2/v2-final-vision"), Path("models/final-v2/v2-final-decision")),
    (Path("models/t4-v1/v1-t4-vision"), Path("models/t4-v1/v1-t4-decision")),
)


def load_final_surface_guard_models(
    vision_dir: Optional[Path] = None,
    decision_dir: Optional[Path] = None,
    prefer_int8_vision: bool = False,
) -> Tuple[Optional[ONNXSurfaceAdvisor], Optional[SmartDecisionMLP]]:
    """Load the locked Vision ONNX + INT8 SmartDecisionMLP pair with safe None fallbacks."""
    if vision_dir is None or decision_dir is None:
        for v_dir, d_dir in DEFAULT_SEARCH_ROOTS:
            if v_dir.exists() and d_dir.exists():
                vision_dir, decision_dir = v_dir, d_dir
                break

    advisor: Optional[ONNXSurfaceAdvisor] = None
    if vision_dir is not None and vision_dir.exists():
        labels_p = vision_dir / "labels.json"
        int8_p = vision_dir / "surface_guard_vision_int8_qdq.onnx"
        fp32_p = vision_dir / "surface_guard_vision_fp32.onnx"
        onnx_p = int8_p if (prefer_int8_vision and int8_p.exists()) else fp32_p
        if onnx_p.exists() and labels_p.exists():
            advisor = ONNXSurfaceAdvisor(onnx_p, labels_p)

    decision_mlp: Optional[SmartDecisionMLP] = None
    if decision_dir is not None and decision_dir.exists():
        for fname in ("smart_mlp_final_int8.npz", "smart_mlp_t4_int8.npz", "smart_mlp_int8.npz"):
            cand = decision_dir / fname
            if cand.exists():
                decision_mlp = SmartDecisionMLP.load_npz(cand)
                break

    return advisor, decision_mlp
```

2. **Deprecate legacy 16-feature 3-class `decision_model.py` on the hot path:**
   * Keep `decision_model.py` untouched only if existing legacy tests import it, and add a top-of-file deprecation note pointing to `smart_decision_model.py`.
   * Ensure `flight_loop_hook.py` and `heads/landing_head.py` default to `SmartDecisionMLP` (22 features, 7 actions) when a decision model is supplied.
3. **Confirm hard outer safety gates remain authoritative** in `heads/landing_head.py` and `arbiter/safety_arbiter.py`:
   * `manual_nfz` / `manual_nlz` → forced `REJECT_HAZARD` / keep-out.
   * `apply_safety_veto()` (`WATER`, `RIPPLE`, `DROPOUT`, `SINKHOLE`, `GLASS_GLARE`) → overrides any ML `LAND_OK` or `EMERGENCY_PERCH`.
   * `NaN` / `Inf` inputs → fail-safe `ESCALATE_UNCERTAIN`.

---

## Phase C — Replace Synthetic Physics Profiles Before Hardware Flight

### Agent Task
Before any real drone flight, replace the `ASSUMED/SYNTHETIC` `sample_class_physics()` profiles in Stage 2 training:

1. Check if `export_pybullet_surface_dataset.py` exists in the repo; if present, run it to export paired `(rgb, depth, nir, ripple_flag, true_class)` frames into `runs/pybullet_surface_pairs.npz`.
2. Add an optional `--real-pairs-npz` loader hook in `train_smart_decision_model.py` (and Cell 6 of the Colab notebook) so real PyBullet or props-off flight-log RGB+Depth+propwash pairs automatically replace `sample_class_physics()` when available.

---

## Phase D — Verification & Edge Latency Benchmark Gate

### Agent Task

1. Add a unit test in `tests/test_smart_decision_model.py` verifying `load_final_surface_guard_models()` loads `surface_guard_vision_fp32.onnx` + `smart_mlp_t4_int8.npz` (when present) and passes all 7 live safety scenarios (`SAFE_LAND_clean`, `mirror_water`, `deceptive_canopy`, `crit_batt_canopy`, `crit_batt_branch`, `nfz_override`, `nan_guard`).
2. Run an end-to-end CPU latency benchmark script (100 iterations of `ONNXSurfaceAdvisor.predict_probs()` + `SmartDecisionMLP.predict()`) and log `p50` / `p95` total latency in ms (target: **< 35 ms** on desktop/SBC CPU).
3. Run the full verification suite and confirm 100% pass:

```bash
python -m py_compile surface_guard_runtime.py smart_decision_model.py training/onnx_advisor.py flight_loop_hook.py heads/landing_head.py
pytest -v
python sim/closed_loop_sim.py
```

4. Report back the test summary, `p50`/`p95` end-to-end latency, and confirm `git status` shows zero untracked binary weights.