"""
EKG-GDS-2026: Dataset for cached (12, 1000) ECG arrays with multi-hot targets.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class EcgDataset(Dataset):
    """
    Wraps cached arrays. Augmentation (training only):
      - per-sample amplitude scale in [scale_min, scale_max]
      - additive Gaussian noise (std in mV)
    """

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        augment: bool = False,
        scale_range: tuple = (0.8, 1.2),
        noise_std: float = 0.01,
        seed: int = 0,
    ):
        assert len(x) == len(y), "x and y must have the same length"
        self.x = x          # float16 cache, converted per item
        self.y = y.astype(np.float32)
        self.augment = augment
        self.scale_range = scale_range
        self.noise_std = noise_std
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        sig = self.x[idx].astype(np.float32)
        if self.augment:
            scale = self._rng.uniform(*self.scale_range)
            sig = sig * np.float32(scale)
            sig = sig + self._rng.normal(0.0, self.noise_std, size=sig.shape).astype(np.float32)
        return torch.from_numpy(sig), torch.from_numpy(self.y[idx])
