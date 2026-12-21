"""
Tests for PTB-XL caching, dataset augmentation, and resumable training,
using a synthetic PTB-XL-shaped directory (no real data needed).
"""

import ast

import numpy as np
import pandas as pd
import pytest
import torch
import wfdb

from src.data.ptbxl import (PROJECT_LEADS, load_cache, prepare_cache, reorder_leads,
                            create_ptbxl_dataloaders, load_ptbxl_metadata)
from src.models.dataset import EcgDataset
from src.models.labels import DIAGNOSIS_CLASSES
from src.models.multiscale_cnn import MultiScaleSEBiGRU
from src.models.train import fit

PTBXL_LEAD_NAMES = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
CODES = ["NORM"] + DIAGNOSIS_CLASSES


def _make_ptbxl(root, n=24):
    """Create a tiny PTB-XL-shaped dataset: database csv, statements csv, 100 Hz WFDB records."""
    rng = np.random.RandomState(0)
    rec_root = root / "records100" / "00000"
    rec_root.mkdir(parents=True)

    rows = []
    for i in range(1, n + 1):
        # i % 5 == 4 -> rhythm-only record (no NORM, no diagnostic code): excluded
        code_sets = [{"NORM": 100.0}, {"1AVB": 80.0, "LVH": 60.0}, {"IRBBB": 90.0}, {"ISCAL": 70.0}, {"AFIB": 100.0}]
        scp = code_sets[i % len(code_sets)]
        name = f"{i:05d}_lr"
        sig = (rng.randn(1000, 12) * 0.1).astype(np.float64)
        wfdb.wrsamp(
            record_name=name,
            fs=100,
            units=["mV"] * 12,
            sig_name=PTBXL_LEAD_NAMES,
            p_signal=sig,
            fmt=["16"] * 12,
            write_dir=str(rec_root),
        )
        rows.append({
            "ecg_id": i,
            "filename_lr": f"records100/00000/{name}",
            "strat_fold": (i % 10) + 1,
            "scp_codes": str(scp),
        })

    pd.DataFrame(rows).set_index("ecg_id").to_csv(root / "ptbxl_database.csv")
    pd.DataFrame({"description": ["x"] * len(CODES)}, index=CODES).to_csv(root / "scp_statements.csv")
    return root


@pytest.fixture(scope="module")
def ptbxl_dir(tmp_path_factory):
    return _make_ptbxl(tmp_path_factory.mktemp("ptbxl"))


def test_reorder_leads_matches_project_order():
    names = PTBXL_LEAD_NAMES[::-1]  # reversed, uppercase names
    x = np.arange(12 * 5, dtype=float).reshape(5, 12)  # (samples, 12) in the reversed order
    out = reorder_leads(x, names)
    assert out.shape == (12, 5)
    # Lead I (position 0 in project order) is the last column in the reversed input
    assert np.allclose(out[0], x[:, names.index("I")])
    assert PROJECT_LEADS == ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def test_prepare_cache_splits_and_targets(ptbxl_dir, tmp_path):
    counts = prepare_cache(ptbxl_dir, tmp_path, limit=None)
    assert counts["skipped"] == 0
    # records 4, 9, 14, 19, 24 are rhythm-only -> excluded
    assert counts["excluded_no_label"] == 5
    assert counts["train"] + counts["val"] + counts["test"] == 19

    data = load_cache(tmp_path / "ptbxl_100hz.npz")
    assert data["X_train"].shape[1:] == (12, 1000)
    assert data["X_train"].dtype == np.float16
    assert data["y_train"].shape[1] == len(DIAGNOSIS_CLASSES)
    # Every target row is multi-hot with values in {0, 1}
    assert set(np.unique(data["y_train"])).issubset({0.0, 1.0})
    # normal ECGs (NORM) are kept as all-zero target rows
    assert (data["y_train"].sum(axis=1) == 0).any()


def test_direct_loaders_match_cached_validation(ptbxl_dir, tmp_path):
    prepare_cache(ptbxl_dir, tmp_path)
    cached = load_cache(tmp_path / "ptbxl_100hz.npz")
    train, val, test, train_labels = create_ptbxl_dataloaders(
        ptbxl_dir, batch_size=4, num_workers=0, preload_to_ram=True,
        train_folds=(1, 2, 3, 4, 5, 6, 8), test_folds=(7,))
    assert len(train.dataset) == len(train_labels)
    assert len(val.dataset) == len(cached["y_val"])
    assert len(test.dataset) > 0
    x, y = val.dataset[0]
    np.testing.assert_allclose(x.numpy(), cached["X_val"][0], atol=2e-4)
    np.testing.assert_array_equal(y.numpy(), cached["y_val"][0])
    df, labels = load_ptbxl_metadata(ptbxl_dir)
    assert len(df) == len(labels) == 19


def test_direct_loaders_reject_overlapping_folds(ptbxl_dir):
    with pytest.raises(ValueError, match="overlap"):
        create_ptbxl_dataloaders(ptbxl_dir, num_workers=0, val_folds=(1,))


def test_prepare_cache_fails_on_unknown_label_code(tmp_path, monkeypatch):
    root = _make_ptbxl(tmp_path / "ptbxl_bad", n=4)
    pd.DataFrame({"description": ["x"]}, index=["NORM"]).to_csv(root / "scp_statements.csv")
    with pytest.raises(ValueError, match="not found in scp_statements"):
        prepare_cache(root, tmp_path / "out")


def test_old_cache_is_rejected(tmp_path):
    path = tmp_path / "legacy.npz"
    np.savez(path, X_train=np.zeros((1, 12, 1000)))
    with pytest.raises(ValueError, match="regenerate"):
        load_cache(path)


def test_dataset_augmentation_changes_signal_but_plain_does_not():
    x = np.ones((4, 12, 1000), dtype=np.float16)
    y = np.zeros((4, 4), dtype=np.float32)
    plain = EcgDataset(x, y, augment=False)
    aug = EcgDataset(x, y, augment=True, seed=1)
    a, _ = plain[0]
    b, _ = aug[0]
    assert a.dtype == torch.float32
    assert torch.allclose(a, torch.ones(12, 1000))
    assert not torch.allclose(b, torch.ones(12, 1000))


def test_fit_writes_checkpoints_and_resumes(tmp_path):
    torch.manual_seed(0)
    rng = np.random.RandomState(0)
    x = (rng.randn(16, 12, 1000) * 0.1).astype(np.float16)
    y = np.zeros((16, 4), dtype=np.float32)
    y[::2, 0] = 1.0
    y[1::2, 3] = 1.0
    train = torch.utils.data.DataLoader(EcgDataset(x, y, augment=True), batch_size=8)
    val = torch.utils.data.DataLoader(EcgDataset(x, y), batch_size=8)

    ckpt = tmp_path / "ckpt"
    model = MultiScaleSEBiGRU(num_classes=4)
    fit(model, train, val, epochs=2, ckpt_dir=ckpt, lr=1e-3)
    assert (ckpt / "last.pt").exists()
    # Classes 0 and 3 have both labels in validation, so validation AUROC is defined
    assert (ckpt / "best.pt").exists()

    # Resume: a second call with more epochs continues from epoch 2 and keeps history
    model2 = MultiScaleSEBiGRU(num_classes=4)
    result = fit(model2, train, val, epochs=3, ckpt_dir=ckpt, lr=1e-3)
    epochs_run = [h["epoch"] for h in result["history"]]
    assert epochs_run == [0, 1, 2]
