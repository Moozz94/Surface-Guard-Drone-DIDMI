"""
Fast, zero-dependency (NumPy-only) Smart Surface Guard Decision Model (v1).
Replaces slow LLM calls on the hot path with calibrated, sub-millisecond tabular
ML inference across the full 7-action Surface Guard decision space.

Portable across Raspberry Pi 5 CPU, Hailo host CPU, RK3588 CPU, or C/Rust export.
Always keep hard physics/NFZ/NLZ safety vetoes (`water_physics.apply_safety_veto`
and `LandingHead` zone checks) authoritative over any ML output.

Feature vector (22 float32 values, all clipped to [0, 1]):
  [0..6]  : 7 canonical RGB CNN probs (GLASS_GLARE, LOOSE_CANOPY, MUD_SWAMP,
            SAFE_LAND, SINKHOLE, SOLID_BRANCH, WATER)
  [7]     : depth_dropout_ratio
  [8]     : depth_porosity_ratio
  [9]     : depth_std_norm       = clip(depth_std_m / 0.50, 0, 1)
  [10]    : slope_norm           = clip(slope_deg / 45.0, 0, 1)
  [11]    : sharpness_norm       = clip(sharpness_var / 200.0, 0, 1)
  [12]    : ripple_flag          (0.0 or 1.0)
  [13]    : nir_mean             ([0, 1])
  [14]    : battery_norm         = clip(battery_pct / 100.0, 0, 1)
  [15]    : rth_margin_norm      = clip((rth_margin_pct + 50.0) / 100.0, 0, 1)
  [16]    : rth_possible_flag    (1.0 if rth_margin_pct > 0.0 else 0.0)
  [17]    : critical_batt_flag   (1.0 if battery_pct <= 3.0 else 0.0)
  [18]    : rgb_top_conf         = max(cnn_probs_7)
  [19]    : rgb_entropy_norm     = H(cnn_probs_7) / log(7)
  [20]    : in_no_land_zone      (0.0 or 1.0)
  [21]    : in_no_fly_zone       (0.0 or 1.0)

Actions (7 classes, aligned with LandingHead & WorldState schema):
  0 = LAND_OK             (advisory only — gated by hard veto + conf floor)
  1 = EMERGENCY_PERCH     (<= 3% battery on solid SAFE_LAND or SOLID_BRANCH)
  2 = DIVERT_PICKUP       (RTH unreachable on viable non-water surface)
  3 = ABORT_WATER         (water / ripple / wet spectral veto)
  4 = HOLD                (non-emergency SOLID_BRANCH; relocate to flat land)
  5 = REJECT_HAZARD       (NFZ/NLZ or physical/surface hazard)
  6 = ESCALATE_UNCERTAIN  (blur, invalid input, low conf, or RGB/depth conflict)
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Tuple, Union
import numpy as np

SMART_FEATURE_DIM = 22
SMART_NUM_CLASSES = 7
SMART_ACTIONS = (
    "LAND_OK",
    "EMERGENCY_PERCH",
    "DIVERT_PICKUP",
    "ABORT_WATER",
    "HOLD",
    "REJECT_HAZARD",
    "ESCALATE_UNCERTAIN",
)
CANONICAL_CLASSES_7 = (
    "GLASS_GLARE",
    "LOOSE_CANOPY",
    "MUD_SWAMP",
    "SAFE_LAND",
    "SINKHOLE",
    "SOLID_BRANCH",
    "WATER",
)
_LOG_7 = float(np.log(7.0))
_ESCALATE_ID = SMART_ACTIONS.index("ESCALATE_UNCERTAIN")
_LAND_OK_ID = SMART_ACTIONS.index("LAND_OK")
_REJECT_ID = SMART_ACTIONS.index("REJECT_HAZARD")
_WATER_ID = SMART_ACTIONS.index("ABORT_WATER")


@dataclass(frozen=True)
class SmartDecisionOutput:
    action: str
    class_id: int
    confidence: float
    probs: Tuple[float, ...]
    escalate: bool
    safety_gated: bool = False


def extract_smart_features(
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
    in_no_land_zone: bool = False,
    in_no_fly_zone: bool = False,
) -> np.ndarray:
    """Pack perception, geometry, spectral, battery/RTH, and zone inputs into float32[22]."""
    p = np.asarray(cnn_probs_7, dtype=np.float32).reshape(-1)
    if p.size != 7 or not np.all(np.isfinite(p)) or float(np.sum(p)) <= 1e-6:
        p = np.full(7, 1.0 / 7.0, dtype=np.float32)
    else:
        p = np.clip(p, 0.0, 1.0)
        p = p / float(np.sum(p))

    top_conf = float(np.max(p))
    ent = float(-np.sum(p * np.log(np.clip(p, 1e-7, 1.0))) / _LOG_7)
    rth_ok = 1.0 if (np.isfinite(rth_margin_pct) and rth_margin_pct > 0.0) else 0.0
    crit_batt = 1.0 if (np.isfinite(battery_pct) and battery_pct <= 3.0) else 0.0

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
            rth_ok,
            crit_batt,
            top_conf,
            ent,
            1.0 if in_no_land_zone else 0.0,
            1.0 if in_no_fly_zone else 0.0,
        ],
        dtype=np.float32,
    )
    return np.clip(np.nan_to_num(feats, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)


def softmax_rows(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(1e-3, float(temperature))
    scaled = logits.astype(np.float32) / t
    s = scaled - np.max(scaled, axis=-1, keepdims=True)
    e = np.exp(s)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(np.float32)


def _quantize_int8(w: np.ndarray) -> Tuple[np.ndarray, float]:
    max_abs = float(np.max(np.abs(w)))
    scale = (max_abs / 127.0) if max_abs > 1e-12 else 1.0
    q = np.clip(np.rint(w / scale), -127, 127).astype(np.int8)
    return q, scale


def _dequant(q: np.ndarray, scale: float) -> np.ndarray:
    return q.astype(np.float32) * np.float32(scale)


def _apply_land_floor(
    probs: np.ndarray,
    land_ok_conf_floor: float,
    features_22: np.ndarray | None = None,
    enforce_hard_gate: bool = False,
) -> SmartDecisionOutput:
    cid = int(np.argmax(probs))
    conf = float(probs[cid])
    gated = False

    if enforce_hard_gate and features_22 is not None:
        # Fail-safe deterministic overrides matching LandingHead / water_physics.
        if features_22[20] > 0.5 or features_22[21] > 0.5:
            return SmartDecisionOutput("REJECT_HAZARD", _REJECT_ID, 1.0, tuple(map(float, probs)), False, True)
        if (
            features_22[12] > 0.5
            or (features_22[6] >= 0.45 and features_22[13] < 0.30)
            or (features_22[7] > 0.45 and features_22[13] < 0.22)
        ):
            return SmartDecisionOutput("ABORT_WATER", _WATER_ID, 1.0, tuple(map(float, probs)), False, True)
        if cid == _LAND_OK_ID and (
            features_22[11] < (25.0 / 200.0)
            or features_22[7] > 0.15
            or features_22[8] > 0.08
            or features_22[9] > (0.10 / 0.50)
            or features_22[10] > (10.0 / 45.0)
            or features_22[16] < 0.5
            or features_22[17] > 0.5
        ):
            cid = _ESCALATE_ID
            gated = True

    if cid == _LAND_OK_ID and conf < land_ok_conf_floor:
        cid = _ESCALATE_ID
        gated = True

    return SmartDecisionOutput(
        action=SMART_ACTIONS[cid],
        class_id=cid,
        confidence=conf,
        probs=tuple(float(v) for v in probs),
        escalate=(cid == _ESCALATE_ID),
        safety_gated=gated,
    )


class SmartDecisionMLP:
    """2-hidden-layer pure-NumPy MLP (FP32 or symmetric per-tensor INT8 NPZ)."""

    def __init__(
        self,
        weights: List[Tuple[np.ndarray, np.ndarray]],
        temperature: float = 1.0,
        land_ok_conf_floor: float = 0.80,
    ) -> None:
        self.weights = [(w.astype(np.float32), b.astype(np.float32)) for w, b in weights]
        self.temperature = float(temperature)
        self.land_ok_conf_floor = float(land_ok_conf_floor)

    def forward_logits(self, x: np.ndarray) -> np.ndarray:
        h = x.astype(np.float32)
        for i, (w, b) in enumerate(self.weights):
            h = h @ w + b
            if i < len(self.weights) - 1:
                h = np.maximum(0.0, h)
        return h

    def forward_probs(self, x: np.ndarray, apply_temperature: bool = True) -> np.ndarray:
        logits = self.forward_logits(x)
        return softmax_rows(logits, self.temperature if apply_temperature else 1.0)

    def predict(self, features_22: np.ndarray, enforce_hard_gate: bool = False) -> SmartDecisionOutput:
        f = np.asarray(features_22, dtype=np.float32)
        if f.shape != (SMART_FEATURE_DIM,) or not np.all(np.isfinite(f)):
            p = tuple(1.0 if i == _ESCALATE_ID else 0.0 for i in range(SMART_NUM_CLASSES))
            return SmartDecisionOutput("ESCALATE_UNCERTAIN", _ESCALATE_ID, 0.0, p, True, True)
        probs = self.forward_probs(f[None, :])[0]
        return _apply_land_floor(probs, self.land_ok_conf_floor, f, enforce_hard_gate)

    def save_npz(self, path: str | Path, int8: bool = False) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, np.ndarray] = {
            "model_kind": np.array("mlp"),
            "int8_mode": np.array(bool(int8)),
            "num_layers": np.array(len(self.weights), dtype=np.int32),
            "temperature": np.array(self.temperature, dtype=np.float32),
            "land_ok_conf_floor": np.array(self.land_ok_conf_floor, dtype=np.float32),
        }
        for i, (w, b) in enumerate(self.weights):
            payload[f"b{i}"] = b.astype(np.float32)
            if int8:
                q, s = _quantize_int8(w)
                payload[f"w{i}_q"] = q
                payload[f"w{i}_s"] = np.array(s, dtype=np.float32)
            else:
                payload[f"w{i}"] = w.astype(np.float32)
        np.savez_compressed(str(out), **payload)
        return out

    @classmethod
    def load_npz(cls, path: str | Path) -> "SmartDecisionMLP":
        data = np.load(str(path), allow_pickle=False)
        n_layers = int(data["num_layers"])
        int8_mode = bool(data["int8_mode"])
        weights = []
        for i in range(n_layers):
            w = _dequant(data[f"w{i}_q"], float(data[f"w{i}_s"])) if int8_mode else data[f"w{i}"]
            weights.append((w, data[f"b{i}"]))
        return cls(
            weights=weights,
            temperature=float(data["temperature"]),
            land_ok_conf_floor=float(data["land_ok_conf_floor"]),
        )


class SmartDecisionGBDT:
    """Pure-NumPy multiclass Gradient-Boosted Decision Trees loaded from compact JSON."""

    def __init__(
        self,
        init_logits: List[float],
        learning_rate: float,
        trees: List[List[dict]],
        temperature: float = 1.0,
        land_ok_conf_floor: float = 0.80,
    ) -> None:
        self.init_logits = np.array(init_logits, dtype=np.float32)
        self.learning_rate = float(learning_rate)
        # trees[round_idx][class_idx] = {"feat":[...], "thr":[...], "left":[...], "right":[...], "val":[...]}
        self.trees = trees
        self.temperature = float(temperature)
        self.land_ok_conf_floor = float(land_ok_conf_floor)

    @staticmethod
    def _eval_tree_batch(tree: dict, x: np.ndarray) -> np.ndarray:
        feat = tree["feat"]
        thr = tree["thr"]
        left = tree["left"]
        right = tree["right"]
        val = tree["val"]
        out = np.empty(x.shape[0], dtype=np.float32)
        for i in range(x.shape[0]):
            node = 0
            while left[node] != -1:
                node = left[node] if x[i, feat[node]] <= thr[node] else right[node]
            out[i] = val[node]
        return out

    def forward_logits(self, x: np.ndarray) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float32)
        logits = np.broadcast_to(self.init_logits[None, :], (xa.shape[0], SMART_NUM_CLASSES)).copy()
        lr = np.float32(self.learning_rate)
        for round_trees in self.trees:
            for c, tree in enumerate(round_trees):
                logits[:, c] += lr * self._eval_tree_batch(tree, xa)
        return logits

    def forward_probs(self, x: np.ndarray, apply_temperature: bool = True) -> np.ndarray:
        return softmax_rows(self.forward_logits(x), self.temperature if apply_temperature else 1.0)

    def predict(self, features_22: np.ndarray, enforce_hard_gate: bool = False) -> SmartDecisionOutput:
        f = np.asarray(features_22, dtype=np.float32)
        if f.shape != (SMART_FEATURE_DIM,) or not np.all(np.isfinite(f)):
            p = tuple(1.0 if i == _ESCALATE_ID else 0.0 for i in range(SMART_NUM_CLASSES))
            return SmartDecisionOutput("ESCALATE_UNCERTAIN", _ESCALATE_ID, 0.0, p, True, True)
        probs = self.forward_probs(f[None, :])[0]
        return _apply_land_floor(probs, self.land_ok_conf_floor, f, enforce_hard_gate)

    def save_json(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_kind": "gbdt",
            "feature_dim": SMART_FEATURE_DIM,
            "num_classes": SMART_NUM_CLASSES,
            "actions": list(SMART_ACTIONS),
            "init_logits": [round(float(v), 6) for v in self.init_logits],
            "learning_rate": round(self.learning_rate, 6),
            "temperature": round(self.temperature, 6),
            "land_ok_conf_floor": round(self.land_ok_conf_floor, 6),
            "trees": self.trees,
        }
        out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: str | Path) -> "SmartDecisionGBDT":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            init_logits=data["init_logits"],
            learning_rate=float(data["learning_rate"]),
            trees=data["trees"],
            temperature=float(data["temperature"]),
            land_ok_conf_floor=float(data["land_ok_conf_floor"]),
        )


def load_smart_decision_model(path: str | Path) -> Union[SmartDecisionMLP, SmartDecisionGBDT]:
    p = Path(path)
    if p.suffix.lower() == ".json":
        return SmartDecisionGBDT.load_json(p)
    return SmartDecisionMLP.load_npz(p)
