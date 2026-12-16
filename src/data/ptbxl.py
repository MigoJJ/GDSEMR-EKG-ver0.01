"""
EKG-GDS-2026: PTB-XL loading and caching for multi-label training.

Expected PTB-XL layout (as in the PhysioNet release):
  <ptbxl_dir>/ptbxl_database.csv     one row per record (ecg_id, filename_lr, strat_fold, scp_codes)
  <ptbxl_dir>/scp_statements.csv     SCP statement table (index = code)
  <ptbxl_dir>/records100/...         100 Hz WFDB records (.hea/.dat); filename_lr points here

Signals are reordered to the project lead order and filtered with the same
ECGPreprocessor used at inference, so training and inference see the same input.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from ..models.labels import DIAGNOSIS_CLASSES, SCP_TO_TARGET, is_normal, scp_to_targets
from ..preprocessor import ECGPreprocessor

PROJECT_LEADS: List[str] = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
SAMPLING_RATE_HZ = 100
N_SAMPLES = 1000
TRAIN_FOLDS = list(range(1, 9))
VAL_FOLDS = [9]
TEST_FOLDS = [10]


def reorder_leads(signal_nx12: np.ndarray, signal_names: Sequence[str]) -> np.ndarray:
    """Return (12, samples) with leads in PROJECT_LEADS order, matching names case-insensitively."""
    upper = [n.strip().upper() for n in signal_names]
    idx = []
    for lead in PROJECT_LEADS:
        key = lead.upper()
        if key not in upper:
            raise ValueError(f"Lead {lead} missing; record has {list(signal_names)}")
        idx.append(upper.index(key))
    return np.ascontiguousarray(signal_nx12[:, idx].T.astype(np.float32))


def load_record(ptbxl_dir: Path, filename_lr: str) -> np.ndarray:
    """Read one 100 Hz WFDB record as (12, 1000) float32 in mV."""
    import wfdb

    rec_path = str(Path(ptbxl_dir) / filename_lr)
    record = wfdb.rdrecord(rec_path)
    if int(record.fs) != SAMPLING_RATE_HZ:
        raise ValueError(f"{filename_lr}: expected {SAMPLING_RATE_HZ} Hz, got {record.fs}")
    sig = reorder_leads(record.p_signal, record.sig_name)
    if sig.shape != (12, N_SAMPLES):
        raise ValueError(f"{filename_lr}: expected (12, {N_SAMPLES}), got {sig.shape}")
    return sig


def load_database(ptbxl_dir: Path) -> pd.DataFrame:
    """Load ptbxl_database.csv and attach parsed SCP codes and multi-hot targets."""
    df = pd.read_csv(Path(ptbxl_dir) / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_dict"] = df["scp_codes"].apply(ast.literal_eval)
    targets = df["scp_dict"].apply(lambda d: scp_to_targets(d))
    df["targets"] = targets
    return df


def check_label_codes(ptbxl_dir: Path, mapping: Dict[str, List[str]] = SCP_TO_TARGET) -> None:
    """Fail fast if a mapped SCP code is not in scp_statements.csv."""
    statements = pd.read_csv(Path(ptbxl_dir) / "scp_statements.csv", index_col=0)
    missing = [c for codes in mapping.values() for c in codes if c not in statements.index]
    if missing:
        raise ValueError(f"SCP codes not found in scp_statements.csv: {missing}")


def prepare_cache(
    ptbxl_dir: Path,
    out_dir: Path,
    limit: Optional[int] = None,
    preprocessor: Optional[ECGPreprocessor] = None,
) -> Dict[str, int]:
    """
    Build filtered float16 arrays per split and write them to out_dir/ptbxl_100hz.npz.

    Returns the number of records per split. Records that fail to load are counted under
    'skipped'. Records with no diagnostic label and no NORM statement (rhythm/form codes
    only) are excluded under 'excluded_no_label' because they are neither normal nor diseased.
    """
    ptbxl_dir, out_dir = Path(ptbxl_dir), Path(out_dir)
    check_label_codes(ptbxl_dir)
    df = load_database(ptbxl_dir)
    if limit is not None:
        df = df.head(limit)

    pre = preprocessor or ECGPreprocessor(sampling_rate=SAMPLING_RATE_HZ)
    splits = {"train": TRAIN_FOLDS, "val": VAL_FOLDS, "test": TEST_FOLDS}
    arrays: Dict[str, Tuple[list, list]] = {k: ([], []) for k in splits}
    skipped = 0
    excluded_no_label = 0

    for ecg_id, row in df.iterrows():
        split = next((name for name, folds in splits.items() if int(row["strat_fold"]) in folds), None)
        if split is None:
            continue
        target_vec = np.asarray(row["targets"], dtype=np.float32)
        if target_vec.sum() == 0 and not is_normal(row["scp_dict"]):
            excluded_no_label += 1
            continue
        try:
            raw = load_record(ptbxl_dir, row["filename_lr"])
        except Exception:
            skipped += 1
            continue
        filtered = pre.filter_signal(raw.astype(np.float64)).astype(np.float16)
        arrays[split][0].append(filtered)
        arrays[split][1].append(target_vec)

    out_dir.mkdir(parents=True, exist_ok=True)
    counts: Dict[str, int] = {"skipped": skipped, "excluded_no_label": excluded_no_label}
    payload = {}
    for split, (xs, ys) in arrays.items():
        x = np.stack(xs) if xs else np.zeros((0, 12, N_SAMPLES), np.float16)
        y = np.stack(ys) if ys else np.zeros((0, len(DIAGNOSIS_CLASSES)), np.float32)
        payload[f"X_{split}"] = x
        payload[f"y_{split}"] = y
        counts[split] = int(len(x))
    np.savez_compressed(out_dir / "ptbxl_100hz.npz", **payload)
    return counts


def load_cache(npz_path: Path) -> Dict[str, np.ndarray]:
    with np.load(Path(npz_path)) as data:
        return {k: data[k] for k in data.files}
