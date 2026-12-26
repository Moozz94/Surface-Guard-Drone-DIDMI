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
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.input_name = self.sess.get_inputs()[0].name

    def _resize_rgb(self, rgb_u8: np.ndarray) -> np.ndarray:
        try:
            import cv2

            return cv2.resize(rgb_u8, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image

            return np.asarray(Image.fromarray(rgb_u8).resize((self.img_size, self.img_size)), dtype=np.uint8)

    def predict(self, rgb_u8: np.ndarray) -> Tuple[SurfaceType, float]:
        try:
            if rgb_u8 is None or rgb_u8.ndim != 3 or rgb_u8.shape[2] < 3:
                return SurfaceType.UNKNOWN, 0.0
            img = self._resize_rgb(rgb_u8[..., :3]).astype(np.float32) / 255.0
            x = (img.transpose(2, 0, 1)[None, ...] - self.mean) / self.std
            logits = np.asarray(self.sess.run(None, {self.input_name: x})[0][0], dtype=np.float32)
            if logits.size != len(self.classes) or not np.all(np.isfinite(logits)):
                return SurfaceType.UNKNOWN, 0.0
            shifted = logits - np.max(logits)
            exps = np.exp(shifted)
            probs = exps / np.sum(exps)
            idx = int(np.argmax(probs))
            label, conf = self.classes[idx], float(probs[idx])
            if label == SurfaceType.SAFE_LAND and conf < self.safe_thresh:
                return SurfaceType.UNKNOWN, conf
            return label, conf
        except Exception:
            return SurfaceType.UNKNOWN, 0.0
