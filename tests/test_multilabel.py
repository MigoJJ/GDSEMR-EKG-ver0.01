"""
Tests for multi-label design: PTB-XL label mapping, AUROC, training loop, and preprocessing.
"""

import json

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.labels import DIAGNOSIS_CLASSES, is_normal, scp_to_targets
from src.models.onnx_classifier import EkgOnnxClassifier, ModelPrediction, export_onnx
from src.models.multiscale_cnn import MultiScaleSEBiGRU
from src.models.train import auroc, build_loss, build_pos_weight, per_class_auroc, train_one_epoch


# ---------- label mapping ----------

def _vec(*targets):
    return [1.0 if c in targets else 0.0 for c in DIAGNOSIS_CLASSES]


def test_norm_is_not_an_output_class():
    assert "NORM" not in DIAGNOSIS_CLASSES
    assert scp_to_targets({"NORM": 100.0}) == [0.0] * len(DIAGNOSIS_CLASSES)
    assert is_normal({"NORM": 100.0}) is True
    assert is_normal({"1AVB": 100.0}) is False


def test_multilabel_record_sets_several_targets():
    assert scp_to_targets({"1AVB": 80.0, "LVH": 60.0}) == _vec("1AVB", "LVH")


def test_right_and_left_incomplete_bbb_are_separate():
    assert scp_to_targets({"IRBBB": 90.0}) == _vec("IRBBB")
    assert scp_to_targets({"ILBBB": 90.0}) == _vec("ILBBB")
    assert "IRBBB" in DIAGNOSIS_CLASSES and "ILBBB" in DIAGNOSIS_CLASSES


def test_low_likelihood_codes_are_ignored():
    assert scp_to_targets({"LVH": 30.0}) == _vec()
    assert scp_to_targets({"LVH": 30.0}, min_likelihood=0.0) == _vec("LVH")


def test_class_list_covers_all_non_norm_diagnostic_codes():
    # PTB-XL 1.0.3 has 44 diagnostic statements; NORM is excluded -> 43 classes
    assert len(DIAGNOSIS_CLASSES) == 43
    assert len(set(DIAGNOSIS_CLASSES)) == len(DIAGNOSIS_CLASSES)


def test_unmapped_codes_are_ignored():
    assert scp_to_targets({"SOMETHING_ELSE": 100.0}) == _vec()


# ---------- AUROC ----------

def test_auroc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert auroc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auroc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_auroc_ties_give_half():
    y = np.array([0, 1, 0, 1])
    assert auroc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)


def test_auroc_matches_pairwise_definition():
    rng = np.random.RandomState(0)
    y = rng.randint(0, 2, size=200)
    s = rng.rand(200)
    pos, neg = s[y == 1], s[y == 0]
    pairwise = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert auroc(y, s) == pytest.approx(pairwise, abs=1e-9)


def test_auroc_nan_when_single_class():
    assert np.isnan(auroc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])))


def test_per_class_auroc_keys():
    y = np.random.RandomState(1).randint(0, 2, size=(50, len(DIAGNOSIS_CLASSES)))
    s = np.random.RandomState(2).rand(50, len(DIAGNOSIS_CLASSES))
    out = per_class_auroc(y, s, DIAGNOSIS_CLASSES)
    assert set(out) == set(DIAGNOSIS_CLASSES)


# ---------- training loop ----------

def test_pos_weight_clipping_and_missing_positives():
    y = np.zeros((100, 4), dtype=np.float32)
    y[:50, 0] = 1
    y[:10, 1] = 1
    y[0, 2] = 1
    with pytest.warns(UserWarning, match="no positive"):
        weights = build_pos_weight(y)
    torch.testing.assert_close(weights, torch.tensor([1., 9., 15., 15.]))
    assert weights.device.type == "cpu"
    assert build_loss(weights).pos_weight is weights


@pytest.mark.parametrize("targets", [np.empty((0, 2)), np.array([0, 1]), np.array([[0, 2]])])
def test_pos_weight_rejects_invalid_targets(targets):
    with pytest.raises(ValueError):
        build_pos_weight(targets)

def test_training_reduces_loss_on_learnable_signal():
    """Smoke test: the model can fit a simple rule (sign of lead I mean) on a tiny set."""
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    n = 32
    x = rng.randn(n, 12, 1000).astype(np.float32) * 0.1
    signs = rng.choice([-1.0, 1.0], size=n)
    x[:, 0, :] += signs[:, None] * 0.5          # lead I carries the label
    y = np.zeros((n, len(DIAGNOSIS_CLASSES)), dtype=np.float32)
    y[:, 0] = (signs > 0)   # first class carries the label
    y[:, 1] = (signs < 0)

    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=16, shuffle=True)
    model = MultiScaleSEBiGRU(num_classes=len(DIAGNOSIS_CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    crit = build_loss()

    first = train_one_epoch(model, loader, opt, crit)
    last = first
    for _ in range(4):
        last = train_one_epoch(model, loader, opt, crit)
    assert last < first


# ---------- export sidecar and preprocessing ----------

@pytest.fixture(scope="module")
def multilabel_model(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("ml") / "model.onnx"
    export_onnx(MultiScaleSEBiGRU(num_classes=len(DIAGNOSIS_CLASSES)), path, trained=True)
    return path


def test_sidecar_declares_multilabel_and_preprocessing(multilabel_model):
    meta = json.loads(multilabel_model.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["task"] == "multilabel"
    assert meta["model"] == "MultiScaleSEBiGRU"
    assert meta["output_activation"] == "sigmoid"
    assert meta["loss"] == "bce_with_logits"
    assert meta["preprocessing"]["bandpass_hz"] == [0.5, 40.0]
    assert meta["trained"] is True


def test_probabilities_in_unit_interval(multilabel_model):
    """Each target gets its own sigmoid probability in [0, 1]."""
    clf = EkgOnnxClassifier(multilabel_model)
    pred = clf.predict(np.random.RandomState(3).randn(12, 1000).astype(np.float32))
    assert set(pred.probabilities) == set(DIAGNOSIS_CLASSES)
    assert all(0.0 <= p <= 1.0 for p in pred.probabilities.values())


def test_positive_labels_threshold():
    pred = ModelPrediction(
        probabilities={"1AVB": 0.8, "IRBBB": 0.6, "LVH": 0.2, "ILBBB": 0.1},
        top_class="1AVB",
        trained=True,
    )
    assert pred.positive_labels(0.5) == ["1AVB", "IRBBB"]
    assert pred.positive_labels(0.9) == []


def test_preprocessing_removes_dc_offset(multilabel_model):
    """Training and inference share the bandpass filter, so a constant offset is removed."""
    clf = EkgOnnxClassifier(multilabel_model)
    out = clf.preprocess(np.full((12, 1000), 1.0, dtype=np.float32))
    assert out.shape == (12, 1000)
    assert abs(float(np.mean(out[:, 300:700]))) < 0.05


# ---------- fp16 inference copy ----------

def test_fp16_conversion_writes_sidecar_and_matches_fp32(multilabel_model, tmp_path):
    from src.models.convert import to_fp16

    fp16_path = to_fp16(multilabel_model, tmp_path / "ekg_multiscale_se_bigru_v2_fp16.onnx")
    assert fp16_path.exists()
    assert fp16_path.stat().st_size < multilabel_model.stat().st_size * 0.6

    meta16 = json.loads(fp16_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta16["precision"] == "fp16"
    assert meta16["source_model"] == multilabel_model.name

    x = np.random.RandomState(4).randn(12, 1000).astype(np.float32)
    p32 = EkgOnnxClassifier(multilabel_model)
    p16 = EkgOnnxClassifier(fp16_path)
    assert p16.precision == "fp16"
    assert p32.precision == "fp32"
    for cls in DIAGNOSIS_CLASSES:
        a = p32.predict(x).probabilities[cls]
        b = p16.predict(x).probabilities[cls]
        assert b == pytest.approx(a, abs=5e-3)
