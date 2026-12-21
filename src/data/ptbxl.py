
"""
EKG-GDS-2026: PTB-XL loading and caching for multi-label training.

Expected PTB-XL layout:
    <ptbxl_dir>/ptbxl_database.csv
    <ptbxl_dir>/scp_statements.csv
    <ptbxl_dir>/records100/...

Features:
    - Strict 100 Hz ECG validation
    - Standard inference preprocessing
    - 43-class multi-label targets
    - Progress bar and ETA
    - Loading and filtering time measurement
    - Error reporting
    - Atomic NPZ cache saving
"""

from __future__ import annotations

import ast
import time
import os
import tempfile

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tqdm.auto import tqdm
from torch.utils.data import Dataset

from ..models.labels import (
    DIAGNOSIS_CLASSES,
    SCP_TO_TARGET,
    is_normal,
    scp_to_targets,
)

from ..preprocessor import (
    ECGPreprocessor,
    PREPROCESSING_VERSION,
)


# ============================================================
# Configuration
# ============================================================

PROJECT_LEADS: List[str] = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
]

SAMPLING_RATE_HZ = 100
N_SAMPLES = 1000

TRAIN_FOLDS = list(range(1, 9))
VAL_FOLDS = [9]
TEST_FOLDS = [10]


# ============================================================
# Lead reordering
# ============================================================

def reorder_leads(
    signal_nx12: np.ndarray,
    signal_names: Sequence[str],
) -> np.ndarray:
    """
    Return (12, samples) with leads in PROJECT_LEADS order.
    """

    upper = [n.strip().upper() for n in signal_names]

    idx = []

    for lead in PROJECT_LEADS:

        key = lead.upper()

        if key not in upper:
            raise ValueError(
                f"Lead {lead} missing; "
                f"record has {list(signal_names)}"
            )

        idx.append(upper.index(key))

    return np.ascontiguousarray(
        signal_nx12[:, idx].T.astype(np.float32)
    )


# ============================================================
# WFDB record loading
# ============================================================

def load_record(
    ptbxl_dir: Path,
    filename_lr: str,
) -> np.ndarray:
    """
    Read one 100 Hz WFDB record.

    Output:
        Shape: (12, 1000)
        Dtype: float32
        Unit: mV
    """

    import wfdb

    rec_path = str(
        Path(ptbxl_dir) / filename_lr
    )

    record = wfdb.rdrecord(rec_path)

    if record.fs != SAMPLING_RATE_HZ:
        raise ValueError(
            f"{filename_lr}: expected "
            f"{SAMPLING_RATE_HZ} Hz, "
            f"got {record.fs}"
        )

    sig = reorder_leads(
        record.p_signal,
        record.sig_name,
    )

    if sig.shape != (12, N_SAMPLES):
        raise ValueError(
            f"{filename_lr}: expected "
            f"(12, {N_SAMPLES}), "
            f"got {sig.shape}"
        )

    if not np.isfinite(sig).all():
        raise ValueError(
            f"{filename_lr}: non-finite ECG samples"
        )

    return sig


# ============================================================
# Database loading
# ============================================================

def load_database(
    ptbxl_dir: Path,
) -> pd.DataFrame:
    """
    Load metadata and attach multi-hot diagnostic targets.
    """

    df = pd.read_csv(
        Path(ptbxl_dir) / "ptbxl_database.csv",
        index_col="ecg_id",
    )

    df["scp_dict"] = df["scp_codes"].apply(
        ast.literal_eval
    )

    df["targets"] = df["scp_dict"].apply(
        lambda d: scp_to_targets(d)
    )

    return df


# ============================================================
# Label mapping validation
# ============================================================

def check_label_codes(
    ptbxl_dir: Path,
    mapping: Dict[str, List[str]] = SCP_TO_TARGET,
) -> None:
    """
    Validate mapped SCP codes.
    """

    statements = pd.read_csv(
        Path(ptbxl_dir) / "scp_statements.csv",
        index_col=0,
    )

    missing = [
        code
        for codes in mapping.values()
        for code in codes
        if code not in statements.index
    ]

    if missing:
        raise ValueError(
            f"SCP codes not found: {missing}"
        )


# ============================================================
# Main cache preparation
# ============================================================

def prepare_cache(
    ptbxl_dir: Path,
    out_dir: Path,
    limit: Optional[int] = None,
    preprocessor: Optional[ECGPreprocessor] = None,
) -> Dict[str, int]:
    """
    Build filtered float16 ECG arrays per split.

    Output:
        out_dir/ptbxl_100hz.npz

    Features:
        - Progress bar
        - Processing speed and ETA
        - Loading/filtering time measurement
        - Error reporting
        - Atomic cache saving
    """

    total_start = time.perf_counter()

    ptbxl_dir = Path(ptbxl_dir)
    out_dir = Path(out_dir)

    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_path = out_dir / "ptbxl_100hz.npz"

    print("=" * 60)
    print("PTB-XL 100 Hz CACHE PREPARATION")
    print("=" * 60)

    print("Dataset:", ptbxl_dir)
    print("Output :", cache_path)
    print("Classes:", len(DIAGNOSIS_CLASSES))

    # --------------------------------------------------------
    # Validate label mapping
    # --------------------------------------------------------

    check_label_codes(ptbxl_dir)

    print(
        "[OK] Label mapping validated.",
        flush=True,
    )

    # --------------------------------------------------------
    # Load database
    # --------------------------------------------------------

    metadata_start = time.perf_counter()

    print(
        "[RUNNING] Loading metadata...",
        flush=True,
    )

    df = load_database(ptbxl_dir)

    if limit is not None:
        df = df.head(limit)

    metadata_elapsed = (
        time.perf_counter() - metadata_start
    )

    print("Records to examine:", len(df))

    print(
        f"Metadata loading: "
        f"{metadata_elapsed:.2f} sec",
        flush=True,
    )

    # --------------------------------------------------------
    # Standard preprocessor
    # --------------------------------------------------------

    pre = preprocessor or ECGPreprocessor(
        sampling_rate=SAMPLING_RATE_HZ
    )

    if (
        type(pre) is not ECGPreprocessor
        or (
            pre.fs,
            pre.lowcut,
            pre.highcut,
            pre.notch_freq,
            pre.filter_order,
        ) != (100, 0.5, 40.0, 60.0, 3)
    ):
        raise ValueError(
            "PTB-XL cache requires the "
            "standard inference preprocessor"
        )

    splits = {
        "train": TRAIN_FOLDS,
        "val": VAL_FOLDS,
        "test": TEST_FOLDS,
    }

    arrays: Dict[str, Tuple[list, list]] = {
        key: ([], [])
        for key in splits
    }

    skipped = 0
    excluded_no_label = 0
    ignored_fold = 0
    processed = 0

    loading_time = 0.0
    filtering_time = 0.0

    # --------------------------------------------------------
    # Process ECG records
    # --------------------------------------------------------

    processing_start = time.perf_counter()

    print(
        "\n[RUNNING] Processing ECG records...",
        flush=True,
    )

    with tqdm(
        total=len(df),
        desc="Preparing PTB-XL",
        unit="ECG",
        mininterval=1.0,
        dynamic_ncols=True,
    ) as progress:

        for ecg_id, row in df.iterrows():

            try:

                fold = int(row["strat_fold"])

                split = next(
                    (
                        name
                        for name, folds in splits.items()
                        if fold in folds
                    ),
                    None,
                )

                if split is None:
                    ignored_fold += 1
                    continue

                target_vec = np.asarray(
                    row["targets"],
                    dtype=np.float32,
                )

                if (
                    target_vec.sum() == 0
                    and not is_normal(row["scp_dict"])
                ):
                    excluded_no_label += 1
                    continue

                # --------------------------------------------
                # WFDB loading
                # --------------------------------------------

                load_start = time.perf_counter()

                try:

                    raw = load_record(
                        ptbxl_dir,
                        row["filename_lr"],
                    )

                except Exception as exc:

                    skipped += 1

                    tqdm.write(
                        f"[LOAD ERROR] ECG {ecg_id}: {exc}"
                    )

                    continue

                finally:

                    loading_time += (
                        time.perf_counter() - load_start
                    )

                # --------------------------------------------
                # ECG filtering
                # --------------------------------------------

                filter_start = time.perf_counter()

                try:

                    filtered = pre.filter_signal(
                        raw.astype(np.float64)
                    ).astype(np.float16)

                    if filtered.shape != (12, N_SAMPLES):
                        raise ValueError(
                            f"Invalid filtered shape: "
                            f"{filtered.shape}"
                        )

                    if not np.isfinite(filtered).all():
                        raise ValueError(
                            "Non-finite filtered ECG"
                        )

                except Exception as exc:

                    tqdm.write(
                        f"[FILTER ERROR] ECG {ecg_id}: {exc}"
                    )

                    # Preserve fail-fast behavior for
                    # preprocessing errors.
                    raise

                finally:

                    filtering_time += (
                        time.perf_counter() - filter_start
                    )

                # --------------------------------------------
                # Store ECG and target
                # --------------------------------------------

                arrays[split][0].append(filtered)
                arrays[split][1].append(target_vec)

                processed += 1

            finally:

                progress.update(1)

                if progress.n % 100 == 0:

                    progress.set_postfix(
                        {
                            "valid": processed,
                            "skipped": skipped,
                            "excluded": excluded_no_label,
                        }
                    )

    processing_elapsed = (
        time.perf_counter() - processing_start
    )

    print(
        "\n[OK] ECG processing completed.",
        flush=True,
    )

    # --------------------------------------------------------
    # Construct NumPy arrays
    # --------------------------------------------------------

    print(
        "[RUNNING] Constructing NumPy arrays...",
        flush=True,
    )

    stack_start = time.perf_counter()

    counts: Dict[str, int] = {
        "skipped": skipped,
        "excluded_no_label": excluded_no_label,
        "ignored_fold": ignored_fold,
    }

    payload = {
        "preprocessing_version": np.array(
            PREPROCESSING_VERSION
        ),
        "classes": np.asarray(
            DIAGNOSIS_CLASSES
        ),
    }

    for split, (xs, ys) in arrays.items():

        x = (
            np.stack(xs)
            if xs
            else np.zeros(
                (0, 12, N_SAMPLES),
                dtype=np.float16,
            )
        )

        y = (
            np.stack(ys)
            if ys
            else np.zeros(
                (0, len(DIAGNOSIS_CLASSES)),
                dtype=np.float32,
            )
        )

        payload[f"X_{split}"] = x
        payload[f"y_{split}"] = y

        counts[split] = int(len(x))

        print(
            f"{split.upper():5s}: "
            f"X={x.shape}, Y={y.shape}"
        )

        # Release per-record arrays after stacking.
        xs.clear()
        ys.clear()

    stack_elapsed = (
        time.perf_counter() - stack_start
    )

    if processed == 0:
        raise ValueError(
            "No valid ECG records were processed"
        )

    if limit is None and any(
        counts[s] == 0
        for s in ("train", "val", "test")
    ):
        raise ValueError(
            "Full cache requires nonempty train, "
            "validation and test splits"
        )

    # --------------------------------------------------------
    # Atomic NPZ saving
    # --------------------------------------------------------

    print(
        "\n[RUNNING] Compressing ECG cache...",
        flush=True,
    )

    save_start = time.perf_counter()

    fd, temp_name = tempfile.mkstemp(
        prefix="ptbxl_100hz_",
        suffix=".tmp.npz",
        dir=out_dir,
    )

    os.close(fd)

    temp_path = Path(temp_name)

    try:

        np.savez_compressed(
            temp_path,
            **payload,
        )

        os.replace(
            temp_path,
            cache_path,
        )

    finally:

        if temp_path.exists():
            temp_path.unlink()

    save_elapsed = (
        time.perf_counter() - save_start
    )

    total_elapsed = (
        time.perf_counter() - total_start
    )

    cache_size_mb = (
        cache_path.stat().st_size / 1024**2
    )

    # --------------------------------------------------------
    # Final performance report
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("PTB-XL PREPARATION COMPLETED")
    print("=" * 60)

    print("Records examined  :", len(df))
    print("Valid records     :", processed)
    print("Skipped records   :", skipped)
    print("Excluded records  :", excluded_no_label)
    print("Ignored folds     :", ignored_fold)

    print("\nDATA SPLITS")

    print("Train             :", counts["train"])
    print("Validation        :", counts["val"])
    print("Test              :", counts["test"])

    print("\nPERFORMANCE")

    print(
        f"Metadata loading  : "
        f"{metadata_elapsed:.2f} sec"
    )

    print(
        f"WFDB loading      : "
        f"{loading_time:.2f} sec"
    )

    print(
        f"ECG filtering     : "
        f"{filtering_time:.2f} sec"
    )

    print(
        f"Processing total  : "
        f"{processing_elapsed:.2f} sec"
    )

    print(
        f"Array stacking    : "
        f"{stack_elapsed:.2f} sec"
    )

    print(
        f"NPZ compression   : "
        f"{save_elapsed:.2f} sec"
    )

    print(
        f"Total elapsed     : "
        f"{total_elapsed / 60:.2f} min"
    )

    print(
        f"Processing speed  : "
        f"{len(df) / max(processing_elapsed, 1e-9):.2f}"
        f" records/sec"
    )

    print(
        f"Cache size        : "
        f"{cache_size_mb:.2f} MiB"
    )

    print("Cache file        :", cache_path)

    print("=" * 60)

    if limit is None:
        print("CACHE READY FOR TRAINING VALIDATION")
    else:
        print("BENCHMARK CACHE COMPLETED")

    print("=" * 60, flush=True)

    return counts


# ============================================================
# Cache loading and validation
# ============================================================

def load_cache(
    npz_path: Path,
) -> Dict[str, np.ndarray]:

    with np.load(
        Path(npz_path),
        allow_pickle=False,
    ) as data:

        if (
            "preprocessing_version" not in data
            or str(data["preprocessing_version"])
            != PREPROCESSING_VERSION
        ):
            raise ValueError(
                "Incompatible PTB-XL cache preprocessing; "
                "regenerate the cache"
            )

        if (
            "classes" not in data
            or data["classes"].tolist()
            != list(DIAGNOSIS_CLASSES)
        ):
            raise ValueError(
                "Incompatible PTB-XL cache class order; "
                "regenerate the cache"
            )

        return {
            key: data[key]
            for key in data.files
        }


# ============================================================
# Metadata loader for on-demand training
# ============================================================

def load_ptbxl_metadata(
    data_dir,
    code_list=DIAGNOSIS_CLASSES,
    min_likelihood=50.0,
):
    """
    Load ordered multi-label targets.
    Retain NORM and exclude unlabeled records.
    """

    code_list = list(code_list)

    if (
        not code_list
        or len(set(code_list)) != len(code_list)
    ):
        raise ValueError(
            "code_list must contain distinct diagnostic codes"
        )

    df = pd.read_csv(
        Path(data_dir) / "ptbxl_database.csv"
    )

    df["scp_codes_dict"] = df["scp_codes"].apply(
        ast.literal_eval
    )

    labels = np.array(
        [
            [
                float(
                    float(codes.get(code, -1))
                    >= min_likelihood
                )
                for code in code_list
            ]
            for codes in df["scp_codes_dict"]
        ],
        dtype=np.float32,
    ).reshape(
        len(df),
        len(code_list),
    )

    keep = (
        labels.sum(axis=1) > 0
    ) | df["scp_codes_dict"].apply(
        lambda codes: is_normal(
            codes,
            min_likelihood,
        )
    ).to_numpy()

    df = df.loc[keep].copy().reset_index(
        drop=True
    )

    df["signal_path_100"] = df["filename_lr"].apply(
        lambda p: str(Path(data_dir) / p)
    )

    return df, labels[keep]


# ============================================================
# PyTorch Dataset
# ============================================================

class PTBXL100HzDataset(Dataset):
    """
    Read validated WFDB records on demand.

    Supports:
        - Standard ECG filtering
        - Optional RAM preload
        - Training-only augmentation
    """

    def __init__(
        self,
        record_paths,
        labels,
        is_train=False,
        target_length=1000,
        amp_scale_range=(0.8, 1.2),
        noise_std=0.01,
        max_shift_samples=30,
        augment_prob=0.8,
        preload_to_ram=False,
    ):

        self.record_paths = list(record_paths)

        self.labels = np.asarray(
            labels,
            dtype=np.float32,
        )

        if (
            self.labels.ndim != 2
            or len(self.labels) != len(self.record_paths)
        ):
            raise ValueError(
                "labels must be a 2D array "
                "matching record_paths"
            )

        if target_length != N_SAMPLES:
            raise ValueError(
                "model requires exactly 1000 samples"
            )

        if (
            not 0 <= augment_prob <= 1
            or max_shift_samples < 0
            or noise_std < 0
        ):
            raise ValueError(
                "invalid augmentation settings"
            )

        if (
            len(amp_scale_range) != 2
            or not 0 < amp_scale_range[0]
            <= amp_scale_range[1]
        ):
            raise ValueError(
                "invalid amplitude range"
            )

        self.is_train = is_train
        self.amp_scale_range = amp_scale_range
        self.noise_std = noise_std
        self.max_shift_samples = max_shift_samples
        self.augment_prob = augment_prob

        self.preprocessor = ECGPreprocessor(
            sampling_rate=SAMPLING_RATE_HZ
        )

        self.cache = (
            [
                self._read(path)
                for path in tqdm(
                    self.record_paths,
                    desc="Preloading ECG",
                    unit="ECG",
                )
            ]
            if preload_to_ram
            else None
        )

    def __len__(self):

        return len(self.record_paths)

    def _read(self, path):

        signal = load_record(
            Path(path).parent,
            Path(path).name,
        )

        if not np.isfinite(signal).all():
            raise ValueError(
                f"Non-finite samples in {path}"
            )

        return self.preprocessor.filter_signal(
            signal.astype(np.float64)
        ).astype(np.float32)

    def __getitem__(self, idx):

        import torch

        signal = (
            self.cache[idx].copy()
            if self.cache is not None
            else self._read(self.record_paths[idx])
        )

        if (
            self.is_train
            and np.random.random() < self.augment_prob
        ):

            # Temporal shift with zero padding.

            if self.max_shift_samples:

                shift = np.random.randint(
                    -self.max_shift_samples,
                    self.max_shift_samples + 1,
                )

                if shift > 0:

                    signal = (
                        np.pad(
                            signal[:, :-shift],
                            ((0, 0), (shift, 0)),
                        )
                        if shift < N_SAMPLES
                        else np.zeros_like(signal)
                    )

                elif shift < 0:

                    signal = (
                        np.pad(
                            signal[:, -shift:],
                            ((0, 0), (0, -shift)),
                        )
                        if -shift < N_SAMPLES
                        else np.zeros_like(signal)
                    )

            # Amplitude scaling and Gaussian noise.

            scale = np.random.uniform(
                *self.amp_scale_range
            )

            lead_scale = np.random.uniform(
                0.95,
                1.05,
                size=(12, 1),
            )

            signal = (
                signal * (scale * lead_scale)
                + np.random.normal(
                    0,
                    self.noise_std,
                    signal.shape,
                )
            )

        return (
            torch.from_numpy(
                np.asarray(
                    signal,
                    dtype=np.float32,
                )
            ),
            torch.from_numpy(
                self.labels[idx]
            ),
        )


# ============================================================
# PyTorch DataLoaders
# ============================================================

def create_ptbxl_dataloaders(
    data_dir,
    code_list=DIAGNOSIS_CLASSES,
    batch_size=64,
    num_workers=2,
    train_folds=tuple(TRAIN_FOLDS),
    val_folds=tuple(VAL_FOLDS),
    test_folds=tuple(TEST_FOLDS),
    preload_to_ram=False,
    min_likelihood=50.0,
):
    """
    Create non-overlapping fold loaders.

    Returns:
        train_loader
        val_loader
        test_loader
        training_labels
    """

    from torch.utils.data import DataLoader
    import torch

    folds = [
        set(train_folds),
        set(val_folds),
        set(test_folds),
    ]

    if any(
        folds[i] & folds[j]
        for i in range(3)
        for j in range(i + 1, 3)
    ):
        raise ValueError(
            "train, validation and test folds "
            "must not overlap"
        )

    df, labels = load_ptbxl_metadata(
        data_dir,
        code_list,
        min_likelihood,
    )

    masks = [
        df["strat_fold"].isin(fold).to_numpy()
        for fold in folds
    ]

    if not all(
        mask.any()
        for mask in masks
    ):
        raise ValueError(
            "each split must contain "
            "at least one eligible record"
        )

    datasets = [
        PTBXL100HzDataset(
            df.loc[
                mask,
                "signal_path_100"
            ].tolist(),
            labels[mask],
            is_train=(i == 0),
            preload_to_ram=preload_to_ram,
        )
        for i, mask in enumerate(masks)
    ]

    loaders = [
        DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(i == 0),
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
        for i, dataset in enumerate(datasets)
    ]

    return (
        *loaders,
        labels[masks[0]],
    )

