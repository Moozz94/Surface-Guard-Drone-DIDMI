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
        base = Path(__file__).resolve().parent
        for v_rel, d_rel in DEFAULT_SEARCH_ROOTS:
            v_cand, d_cand = base / v_rel, base / d_rel
            if v_cand.exists() and d_cand.exists():
                vision_dir, decision_dir = v_cand, d_cand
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
