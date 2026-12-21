"""
EKG-GDS-2026: ONNX export and inference wrapper for ECG diagnostic models.

Multi-label output: each target has an independent sigmoid probability.
Each exported `<name>.onnx` has a sidecar `<name>.json` recording the class order,
output activation, the preprocessing applied before inference, and whether the weights
were actually trained. Outputs from a model with `"trained": false` are placeholders
and must not be used for diagnosis.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np

from ..preprocessor import ECGPreprocessor, PREPROCESSING_VERSION
from .labels import DIAGNOSIS_CLASSES
from .multiscale_cnn import INPUT_LEADS, INPUT_SAMPLES

__all__ = ["DIAGNOSIS_CLASSES", "ModelPrediction", "EkgOnnxClassifier", "export_onnx"]

SAMPLING_RATE_HZ = 100
PREPROCESSING = {
    "module": "src.preprocessor.ECGPreprocessor",
    "version": PREPROCESSING_VERSION,
    "bandpass_implementation": "butterworth_sosfiltfilt",
    "filter_order": 3,
    "bandpass_hz": [0.5, 40.0],
    "notch_hz": 60.0,
    "notch_applied": False,  # 60 Hz is above Nyquist at 100 Hz
    "baseline_correction": True,
    "applied_at": "EkgOnnxClassifier.predict",
}


def export_onnx(
    model,
    onnx_path: Union[str, Path],
    classes: Optional[List[str]] = None,
    trained: bool = False,
    opset: int = 17,
) -> Path:
    """Export an ECG model to ONNX (batch axis dynamic) and write metadata."""
    import torch

    onnx_path = Path(onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    classes = list(classes or DIAGNOSIS_CLASSES)

    model = model.eval().cpu()
    dummy = torch.zeros(1, INPUT_LEADS, INPUT_SAMPLES, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["ecg_mv"],
        output_names=["logits"],
        dynamic_axes={"ecg_mv": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )

    meta = {
        "model": type(model).__name__,
        "trained": bool(trained),
        "classes": classes,
        "task": "multilabel",
        "precision": "fp32",
        "output_name": "logits",
        "output_activation": "sigmoid",
        "loss": "bce_with_logits",
        "input_name": "ecg_mv",
        "input_shape": [INPUT_LEADS, INPUT_SAMPLES],
        "input_units": "mV",
        "sampling_rate_hz": SAMPLING_RATE_HZ,
        "preprocessing": PREPROCESSING,
        "lead_order": ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
    }
    onnx_path.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return onnx_path


@dataclass
class ModelPrediction:
    """Independent per-target probabilities from the diagnostic model."""
    probabilities: Dict[str, float]
    top_class: str
    trained: bool

    @property
    def is_placeholder(self) -> bool:
        return not self.trained

    def positive_labels(self, threshold: float = 0.5) -> List[str]:
        """Targets whose probability meets the threshold (several may be positive)."""
        return [cls for cls, p in self.probabilities.items() if p >= threshold]


class EkgOnnxClassifier:
    """Runs the exported ONNX model with onnxruntime (CPU). Applies the training preprocessing."""

    def __init__(self, onnx_path: Union[str, Path]):
        import onnxruntime as ort

        onnx_path = Path(onnx_path)
        meta_path = onnx_path.with_suffix(".json")
        if not meta_path.exists():
            raise FileNotFoundError(f"Sidecar metadata not found: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if self.meta.get("preprocessing", {}).get("version") != PREPROCESSING_VERSION:
            raise ValueError("Model preprocessing is incompatible; use matching code or retrain and export")
        if self.meta.get("output_activation", "sigmoid") != "sigmoid":
            raise ValueError("Only sigmoid (multi-label) outputs are supported")
        self.classes: List[str] = self.meta["classes"]
        self.trained: bool = bool(self.meta.get("trained", False))
        self.precision: str = self.meta.get("precision", "fp32")
        self._pre = ECGPreprocessor(sampling_rate=int(self.meta.get("sampling_rate_hz", SAMPLING_RATE_HZ)))
        self.session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._input_name = self.session.get_inputs()[0].name

    def preprocess(self, ecg_12x1000_mv: np.ndarray) -> np.ndarray:
        """Same filtering the model was trained with (ECGPreprocessor)."""
        return self._pre.filter_signal(np.asarray(ecg_12x1000_mv, dtype=np.float64)).astype(np.float32)

    def predict(self, ecg_12x1000_mv: np.ndarray) -> ModelPrediction:
        """Classify one 12-lead ECG of shape (12, 1000) in mV (raw, unfiltered)."""
        x = np.asarray(ecg_12x1000_mv, dtype=np.float32)
        if x.shape != (INPUT_LEADS, INPUT_SAMPLES):
            raise ValueError(f"Expected input shape {(INPUT_LEADS, INPUT_SAMPLES)}, got {x.shape}")

        x = self.preprocess(x)
        logits = self.session.run(None, {self._input_name: x[np.newaxis, ...]})[0][0]
        probs = 1.0 / (1.0 + np.exp(-logits.astype(np.float64)))

        prob_map = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        top = max(prob_map, key=prob_map.get)
        return ModelPrediction(probabilities=prob_map, top_class=top, trained=self.trained)
