"""
EKG-GDS-2026: Diagnostic pipeline combining the 4th Universal Definition rule engine
with the 1D-ResNet18 ONNX model.

Decision policy:
- STEMI status is decided only by the rule engine (clinical_engine.assess_stemi).
  The model never sets or clears a STEMI flag.
- Model output is reported as supporting evidence. It is shown as a finding only when
  the model has trained weights. Untrained (placeholder) output is labeled as such.
- Where the model and a simple rule-based proxy disagree (LVH voltage, 1st-degree AV block),
  a review alert is raised.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from .clinical_engine import StemiAssessment, assess_stemi
from .feature_extractor import QuantitativeFeatures
from .models.onnx_classifier import EkgOnnxClassifier, ModelPrediction

MODEL_PROB_ALERT = 0.50   # model finding is reported at or above this probability
PR_PROLONGED_MS = 200.0   # 1st-degree AV block proxy: PR > 200 ms


@dataclass
class DiagnosticReport:
    """Combined rule-based and model-based findings for one ECG."""
    stemi: StemiAssessment
    model_status: str                       # "ACTIVE" | "PLACEHOLDER_UNTRAINED" | "NOT_LOADED"
    model: Optional[ModelPrediction]
    alerts: List[str] = field(default_factory=list)

    @property
    def stemi_suspected(self) -> bool:
        return self.stemi.stemi_suspected

    def summary(self) -> str:
        lines = ["Diagnostic Report (rules + AI):"]
        if self.stemi.stemi_suspected:
            lines.append(
                f"  - STEMI (4th UD): SUSPECTED, region={self.stemi.affected_region}, "
                f"leads={', '.join(self.stemi.elevated_leads)}"
            )
        else:
            lines.append("  - STEMI (4th UD): not met")
        for reason in self.stemi.reasons:
            lines.append(f"      · {reason}")

        if self.model_status == "NOT_LOADED":
            lines.append("  - AI model: NOT LOADED (rule-based result only)")
        elif self.model_status == "PLACEHOLDER_UNTRAINED":
            lines.append("  - AI model: PLACEHOLDER (untrained weights, not for diagnosis)")
        else:
            probs = ", ".join(f"{k}={v:.2f}" for k, v in self.model.probabilities.items())
            lines.append(f"  - AI model: top={self.model.top_class} | {probs}")

        for alert in self.alerts:
            lines.append(f"  ! {alert}")
        return "\n".join(lines)


class DiagnosticPipeline:
    """Runs rule-based STEMI assessment and, when available, the ONNX diagnostic model."""

    def __init__(self, onnx_path: Optional[Union[str, Path]] = None):
        self.classifier: Optional[EkgOnnxClassifier] = None
        if onnx_path is not None and Path(onnx_path).exists():
            self.classifier = EkgOnnxClassifier(onnx_path)

    def run(
        self,
        features: QuantitativeFeatures,
        ecg_12x1000_mv: np.ndarray,
        patient_sex: str = "M",
        patient_age: Optional[float] = None,
    ) -> DiagnosticReport:
        stemi = assess_stemi(features.st_deviations_mv, patient_sex=patient_sex, patient_age=patient_age)

        model: Optional[ModelPrediction] = None
        if self.classifier is None:
            status = "NOT_LOADED"
        else:
            model = self.classifier.predict(ecg_12x1000_mv)
            status = "ACTIVE" if model.trained else "PLACEHOLDER_UNTRAINED"

        alerts = self._build_alerts(features, stemi, model, status)
        return DiagnosticReport(stemi=stemi, model_status=status, model=model, alerts=alerts)

    @staticmethod
    def _build_alerts(
        features: QuantitativeFeatures,
        stemi: StemiAssessment,
        model: Optional[ModelPrediction],
        status: str,
    ) -> List[str]:
        alerts: List[str] = []

        if stemi.stemi_suspected:
            alerts.append(
                f"STEMI suspected ({stemi.affected_region}): immediate clinician review required"
            )

        if status == "NOT_LOADED":
            alerts.append("AI model not loaded: no model-based findings")
            return alerts
        if status == "PLACEHOLDER_UNTRAINED":
            alerts.append("AI model weights are untrained: model output is excluded from findings")
            return alerts

        # Model findings (only when trained)
        for cls, prob in model.probabilities.items():
            if cls == "NORMAL" or prob < MODEL_PROB_ALERT:
                continue
            alerts.append(f"AI finding: {cls} (p={prob:.2f})")

        # Cross-check model vs rule-based proxies
        rule_lvh = features.lvh_voltage_criteria
        model_lvh = model.probabilities.get("LVH", 0.0) >= MODEL_PROB_ALERT
        if model_lvh != rule_lvh:
            alerts.append(
                f"Discordance LVH: AI={'positive' if model_lvh else 'negative'}, "
                f"voltage criteria={'positive' if rule_lvh else 'negative'} -> review"
            )

        rule_av1 = features.pr_interval_ms > PR_PROLONGED_MS
        model_av1 = model.probabilities.get("AV_BLOCK_1ST", 0.0) >= MODEL_PROB_ALERT
        if model_av1 != rule_av1:
            alerts.append(
                f"Discordance AV block: AI={'positive' if model_av1 else 'negative'}, "
                f"PR={features.pr_interval_ms:.0f}ms -> review"
            )

        return alerts
