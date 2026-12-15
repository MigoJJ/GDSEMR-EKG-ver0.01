"""
Tests for the 1D-ResNet18 model, ONNX export/inference, and the rules + AI diagnostic pipeline.
"""

import numpy as np
import pytest
import torch

from src.clinical_engine import assess_stemi
from src.diagnostic_pipeline import DiagnosticPipeline, DiagnosticReport
from src.feature_extractor import QuantitativeFeatures
from src.models.onnx_classifier import (
    DIAGNOSIS_CLASSES,
    EkgOnnxClassifier,
    ModelPrediction,
    export_onnx,
)
from src.models.resnet1d import ResNet1D18


def _features(st_devs, pr_ms=160.0, lvh=False) -> QuantitativeFeatures:
    return QuantitativeFeatures(
        heart_rate_bpm=70.0, rhythm_regular=True, rr_cv=0.02,
        pr_interval_ms=pr_ms, qrs_duration_ms=90.0, qt_interval_ms=400.0,
        qtc_bazett_ms=420.0, qtc_fridericia_ms=410.0,
        heart_axis_deg=30.0, heart_axis_category="Normal Axis",
        sokolow_lyon_mv=1.0, cornell_voltage_mv=1.0, lvh_voltage_criteria=lvh,
        st_deviations_mv=st_devs,
        stemi_suspected=False, st_elevation_leads=[], stemi_region=None,
        reciprocal_depression=False,
    )


@pytest.fixture(scope="module")
def exported_model(tmp_path_factory):
    """Randomly initialized (untrained) model exported to ONNX, shared across tests."""
    torch.manual_seed(0)
    model = ResNet1D18(num_classes=len(DIAGNOSIS_CLASSES))
    path = tmp_path_factory.mktemp("models") / "ekg_resnet18.onnx"
    export_onnx(model, path, trained=False)
    return model, path


def test_resnet18_output_shape():
    model = ResNet1D18(num_classes=4).eval()
    with torch.no_grad():
        out = model(torch.randn(3, 12, 1000))
    assert out.shape == (3, 4)


def test_onnx_matches_torch_output(exported_model):
    """ONNX logits match PyTorch on the same preprocessed input; probabilities are sigmoid."""
    model, path = exported_model
    x = np.random.RandomState(1).randn(12, 1000).astype(np.float32)
    clf = EkgOnnxClassifier(path)
    x_pre = clf.preprocess(x)
    with torch.no_grad():
        ref_logits = model(torch.from_numpy(x_pre[None])).numpy()[0]
    ref_probs = 1.0 / (1.0 + np.exp(-ref_logits))

    pred = clf.predict(x)
    for i, cls in enumerate(DIAGNOSIS_CLASSES):
        assert pred.probabilities[cls] == pytest.approx(ref_probs[i], abs=1e-3)


def test_placeholder_model_is_marked_untrained(exported_model):
    _, path = exported_model
    clf = EkgOnnxClassifier(path)
    pred = clf.predict(np.zeros((12, 1000), dtype=np.float32))
    assert pred.is_placeholder is True
    assert all(0.0 <= p <= 1.0 for p in pred.probabilities.values())
    assert pred.top_class in DIAGNOSIS_CLASSES


def test_predict_rejects_wrong_shape(exported_model):
    _, path = exported_model
    with pytest.raises(ValueError):
        EkgOnnxClassifier(path).predict(np.zeros((1000, 12), dtype=np.float32))


def test_pipeline_without_model_uses_rules_only():
    st = {"V1": 0.0, "V2": 0.30, "V3": 0.28, "V4": 0.02, "II": -0.08, "aVF": 0.0}
    pipe = DiagnosticPipeline(onnx_path=None)
    report = pipe.run(_features(st), np.zeros((12, 1000), np.float32), patient_sex="M", patient_age=55)

    assert report.model_status == "NOT_LOADED"
    assert report.model is None
    assert report.stemi_suspected is True
    assert report.stemi.affected_region == "ANTERIOR"
    assert any("STEMI suspected" in a for a in report.alerts)


def test_pipeline_missing_file_is_not_loaded(tmp_path):
    pipe = DiagnosticPipeline(onnx_path=tmp_path / "missing.onnx")
    assert pipe.classifier is None


def test_placeholder_model_output_is_excluded_from_findings(exported_model):
    _, path = exported_model
    pipe = DiagnosticPipeline(onnx_path=path)
    report = pipe.run(_features({"I": 0.0}), np.zeros((12, 1000), np.float32), patient_sex="M", patient_age=40)

    assert report.model_status == "PLACEHOLDER_UNTRAINED"
    assert report.model is not None
    assert not any("AI finding" in a or "Discordance" in a for a in report.alerts)
    assert any("untrained" in a for a in report.alerts)


def test_model_cannot_set_stemi_flag(exported_model):
    """Even if the model were confident about something, STEMI stays rule-based."""
    _, path = exported_model
    pipe = DiagnosticPipeline(onnx_path=path)
    report = pipe.run(_features({"I": 0.0, "II": 0.0}), np.zeros((12, 1000), np.float32), patient_sex="M", patient_age=40)
    assert report.stemi_suspected is False


def test_discordance_alerts_when_model_trained():
    """Trained-model alerts: model-vs-rule disagreement is flagged for review."""
    pred = ModelPrediction(
        probabilities={"NORMAL": 0.1, "AV_BLOCK_1ST": 0.7, "INCOMPLETE_BBB": 0.1, "LVH": 0.1},
        top_class="AV_BLOCK_1ST",
        trained=True,
    )
    # PR is normal (160 ms) but model says 1st-degree AV block -> discordance
    alerts = DiagnosticPipeline._build_alerts(
        _features({"I": 0.0}, pr_ms=160.0, lvh=False),
        assess_stemi({"I": 0.0}, "M", 40),
        pred,
        "ACTIVE",
    )
    assert any("AI finding: AV_BLOCK_1ST" in a for a in alerts)
    assert any("Discordance AV block" in a for a in alerts)
    assert not any("Discordance LVH" in a for a in alerts)


def test_stemi_age_unknown_is_reported_as_reason():
    result = assess_stemi({"V2": 0.22, "V3": 0.22}, patient_sex="M", patient_age=None)
    assert any("Age unknown" in r for r in result.reasons)


def test_report_summary_renders():
    report = DiagnosticReport(
        stemi=assess_stemi({"I": 0.0}, "M", 40),
        model_status="NOT_LOADED",
        model=None,
        alerts=["AI model not loaded: no model-based findings"],
    )
    text = report.summary()
    assert "STEMI (4th UD): not met" in text
    assert "NOT LOADED" in text
