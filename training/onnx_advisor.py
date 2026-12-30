"""
Bounded, fail-safe ONNXRuntime advisor wrapper for Surface Guard.
Drop the trained `surface_guard_mobilenetv3_small.onnx` + `labels.json`
into `models/` (gitignored) and pass `advisor.predict` to SurfaceGuardModule.

Zero PyTorch dependency — runs lean on Raspberry Pi / CPU / laptop.
Always returns (SurfaceType.UNKNOWN, 0.0) on any error, NaN, or low confidence.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple
import numpy as np

from contracts import SurfaceType


class ONNXSurfaceAdvisor:
    """Thread-safe CPU ONNX advisory classifier matching training labels.json."""

    def __init__(self, onnx_path: str | Path, labels_path: str | Path, safe_thresh: float = 0.90) -> None:
        import onnxruntime as ort

        meta = json.loads(Path(labels_path).read_text(encoding="utf-8"))
        self.img_size = int(meta["img_size"])
        self.mean = np.array(meta["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(meta["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.classes = [SurfaceType(c) for c in meta["classes"]]
        self.safe_thresh = float(safe_thresh)  # TODO(measure): calibrate via temperature scaling on flights
        self.temperature = max(1e-3, float(meta.get("temperature", 1.0)))
        if not np.isfinite(self.temperature):
            self.temperature = 1.0
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def _resize_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        try:
            import cv2

            return cv2.resize(rgb_u8, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image

            return np.asarray(Image.fromarray(rgb_u8).resize((self.img_size, self.img_size)), dtype=np.uint8)

    CANONICAL_7 = (
        SurfaceType.GLASS_GLARE,
        SurfaceType.LOOSE_CANOPY,
        SurfaceType.MUD_SWAMP,
        SurfaceType.SAFE_LAND,
        SurfaceType.SINKHOLE,
        SurfaceType.SOLID_BRANCH,
        SurfaceType.WATER,
    )

    def predict_probs(self, rgb_u8: np.ndarray) -> Tuple[SurfaceType, float, np.ndarray]:
        uniform = np.full(7, 1.0 / 7.0, dtype=np.float32)
        try:
            if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
                return SurfaceType.UNKNOWN, 0.0, uniform
            img = self._resize_rgb(rgb_u8[..., :3]).astype(np.float32) / 255.0
            x = (img.transpose(2, 0, 1)[None, ...] - self.mean) / self.std
            logits = np.asarray(self.sess.run(None, {self.input_name: x})[0][0], dtype=np.float32)
            if logits.size != len(self.classes) or not np.all(np.isfinite(logits)):
                return SurfaceType.UNKNOWN, 0.0, uniform
            scaled = logits / np.float32(self.temperature)
            shifted = scaled - np.max(scaled)
            exps = np.exp(shifted)
            raw_probs = (exps / np.sum(exps)).astype(np.float32)
            # Re-index safely into CANONICAL_7 order (never assumes hardcoded index order!)
            canon_probs = np.zeros(7, dtype=np.float32)
            for src_i, cls in enumerate(self.classes):
                if cls in self.CANONICAL_7:
                    canon_probs[self.CANONICAL_7.index(cls)] = raw_probs[src_i]
            idx = int(np.argmax(raw_probs))
            label, conf = self.classes[idx], float(raw_probs[idx])
            if label == SurfaceType.SAFE_LAND and conf < self.safe_thresh:
                return SurfaceType.UNKNOWN, conf, canon_probs
            return label, conf, canon_probs
        except Exception:
            return SurfaceType.UNKNOWN, 0.0, uniform

    def predict(self, rgb_u8: np.ndarray) -> Tuple[SurfaceType, float]:
        label, conf, _ = self.predict_probs(rgb_u8)
        return label, conf
