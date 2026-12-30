"""
DEPRECATED (legacy 16-feature, 3-class hot-path MLP):
Use `smart_decision_model.py` (22-feature, 7-action `SmartDecisionMLP`) and
`surface_guard_runtime.load_final_surface_guard_models()` for production runtime.
Kept intact solely for backwards compatibility with legacy unit tests.

Ultra-small (<5 KB) pure-NumPy RGB+Depth Decision Model with INT8 weight quantization.
Zero external deps beyond NumPy — portable across Pi 5 CPU, Hailo host CPU, RK3588 CPU, C/Rust.

Architecture: 2-layer MLP (16 -> 24 -> 3, ReLU) = 483 parameters.
  Inputs (16 float32 features, all normalized [0, 1]):
    [0..6] : 7 RGB CNN probabilities (GLASS_GLARE, LOOSE_CANOPY, MUD_SWAMP,
             SAFE_LAND, SINKHOLE, SOLID_BRANCH, WATER)
    [7]    : depth_dropout_ratio
    [8]    : depth_porosity_ratio
    [9]    : depth_std_norm  = clip(depth_std_m / 0.50, 0, 1)
    [10]   : slope_norm      = clip(slope_deg / 45.0, 0, 1)
    [11]   : sharpness_norm  = clip(sharpness_var / 200.0, 0, 1)
    [12]   : ripple_flag     (0.0 or 1.0)
    [13]   : nir_mean        ([0, 1])
    [14]   : battery_norm    = clip(battery_pct / 100.0, 0, 1)
    [15]   : rth_margin_norm = clip((rth_margin_pct + 50.0) / 100.0, 0, 1)

  Outputs (3 classes):
    0 = LAND_CANDIDATE  (advisory ONLY — always gated by apply_safety_veto!)
    1 = REJECT_HAZARD
    2 = ESCALATE_LLM    (wake up quantized 0.5B/1.5B thinking LLM on WorldState JSON)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple
import numpy as np

FEATURE_DIM = 16
HIDDEN_DIM = 24
NUM_CLASSES = 3
DECISION_LABELS = ("LAND_CANDIDATE", "REJECT_HAZARD", "ESCALATE_LLM")


@dataclass(frozen=True)
class DecisionOutput:
    label: str
    class_id: int
    confidence: float
    probs: Tuple[float, float, float]
    escalate_llm: bool


def extract_features(
    cnn_probs_7: np.ndarray,
    depth_dropout: float,
    depth_porosity: float,
    depth_std_m: float,
    slope_deg: float,
    sharpness_var: float,
    ripple_detected: bool,
    nir_mean: float,
    battery_pct: float,
    rth_margin_pct: float,
) -> np.ndarray:
    """Pack RGB probabilities + depth/physics/battery scalars into a 16-element float32 vector."""
    p = np.asarray(cnn_probs_7, dtype=np.float32).reshape(-1)
    if p.size != 7 or not np.all(np.isfinite(p)):
        p = np.full(7, 1.0 / 7.0, dtype=np.float32)
    feats = np.array(
        [
            *p.tolist(),
            depth_dropout,
            depth_porosity,
            depth_std_m / 0.50,
            slope_deg / 45.0,
            sharpness_var / 200.0,
            1.0 if ripple_detected else 0.0,
            nir_mean,
            battery_pct / 100.0,
            (rth_margin_pct + 50.0) / 100.0,
        ],
        dtype=np.float32,
    )
    return np.clip(np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def _dequant(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale)


def _softmax(x: np.ndarray) -> np.ndarray:
    s = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(s)
    return e / np.sum(e, axis=-1, keepdims=True)


class TinyDecisionMLP:
    """Fast CPU inference wrapper supporting both FP32 and symmetric INT8 NPZ weights."""

    def __init__(
        self,
        w1: np.ndarray,
        b1: np.ndarray,
        w2: np.ndarray,
        b2: np.ndarray,
        escalate_conf_floor: float = 0.65,
    ) -> None:
        self.w1 = w1.astype(np.float32)
        self.b1 = b1.astype(np.float32)
        self.w2 = w2.astype(np.float32)
        self.b2 = b2.astype(np.float32)
        self.escalate_conf_floor = float(escalate_conf_floor)

    @classmethod
    def load_npz(cls, path: str | Path, escalate_conf_floor: float = 0.65) -> "TinyDecisionMLP":
        data = np.load(str(path))
        if "int8_mode" in data and bool(data["int8_mode"]):
            w1 = _dequant(data["w1_q"], float(data["w1_scale"]))
            w2 = _dequant(data["w2_q"], float(data["w2_scale"]))
        else:
            w1 = data["w1"]
            w2 = data["w2"]
        return cls(w1, data["b1"], w2, data["b2"], escalate_conf_floor=escalate_conf_floor)

    def forward_probs(self, x: np.ndarray) -> np.ndarray:
        """Accepts shape (16,) or (N, 16) float32; returns class probs."""
        h = np.maximum(0.0, x @ self.w1 + self.b1)
        return _softmax(h @ self.w2 + self.b2)

    def predict(self, features_16: np.ndarray) -> DecisionOutput:
        if features_16.shape != (FEATURE_DIM,) or not np.all(np.isfinite(features_16)):
            return DecisionOutput("ESCALATE_LLM", 2, 0.0, (0.0, 0.0, 1.0), True)
        probs = self.forward_probs(features_16[None, :])[0]
        cid = int(np.argmax(probs))
        conf = float(probs[cid])
        # Low-confidence LAND_CANDIDATE must escalate rather than blindly clear landing
        if cid == 0 and conf < self.escalate_conf_floor:
            return DecisionOutput("ESCALATE_LLM", 2, conf, (float(probs[0]), float(probs[1]), float(probs[2])), True)
        return DecisionOutput(
            DECISION_LABELS[cid],
            cid,
            conf,
            (float(probs[0]), float(probs[1]), float(probs[2])),
            escalate_llm=(cid == 2),
        )


def quantize_weights_int8(w: np.ndarray) -> Tuple[np.ndarray, float]:
    """Symmetric per-tensor INT8 quantization (ideal for tiny MLP dense weights)."""
    max_abs = float(np.max(np.abs(w)))
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale


def save_decision_model_npz(
    path: str | Path,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
    int8: bool = False,
) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if int8:
        w1_q, w1_s = quantize_weights_int8(w1)
        w2_q, w2_s = quantize_weights_int8(w2)
        np.savez_compressed(
            str(out),
            int8_mode=np.array(True),
            w1_q=w1_q,
            w1_scale=np.array(w1_s, dtype=np.float32),
            b1=b1.astype(np.float32),
            w2_q=w2_q,
            w2_scale=np.array(w2_s, dtype=np.float32),
            b2=b2.astype(np.float32),
        )
    else:
        np.savez_compressed(
            str(out),
            int8_mode=np.array(False),
            w1=w1.astype(np.float32),
            b1=b1.astype(np.float32),
            w2=w2.astype(np.float32),
            b2=b2.astype(np.float32),
        )
    return out
