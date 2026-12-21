"""Zero-phase ECG filtering with second-order sections and baseline correction."""

from __future__ import annotations

import numpy as np
from scipy import signal

PREPROCESSING_VERSION = "sos_bandpass_median_v1"


class ECGPreprocessor:
    """Bandpass and optional notch followed by the existing median correction."""

    def __init__(self, sampling_rate: int = 100, lowcut: float = 0.5,
                 highcut: float = 40.0, notch_freq: float = 60.0,
                 filter_order: int = 3):
        if not np.isfinite(sampling_rate) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be positive and finite")
        nyquist = sampling_rate / 2
        safe_highcut = min(highcut, nyquist - 1.0)
        if not np.isfinite(lowcut) or not np.isfinite(safe_highcut) or not 0 < lowcut < safe_highcut < nyquist:
            raise ValueError("bandpass cutoffs must be ordered and below Nyquist")
        if not isinstance(filter_order, int) or isinstance(filter_order, bool) or filter_order < 1:
            raise ValueError("filter_order must be a positive integer")
        if not np.isfinite(notch_freq) or notch_freq <= 0:
            raise ValueError("notch_freq must be positive and finite")
        self.fs, self.lowcut, self.highcut = sampling_rate, lowcut, safe_highcut
        self.notch_freq, self.filter_order = notch_freq, filter_order
        self.sos_band = signal.butter(filter_order, [lowcut, safe_highcut],
                                      btype="bandpass", fs=sampling_rate, output="sos")
        self.sos_notch = None
        if notch_freq < nyquist:
            b, a = signal.iirnotch(w0=notch_freq, Q=30.0, fs=sampling_rate)
            self.sos_notch = signal.tf2sos(b, a)

    def filter_signal(self, raw_signal: np.ndarray) -> np.ndarray:
        """Filter a (12, samples), (samples, 12), or (samples, 1) array in mV."""
        data = np.asarray(raw_signal, dtype=np.float64)
        if data.ndim != 2 or 0 in data.shape:
            raise ValueError("ECG signal must be a nonempty two-dimensional array")
        if not np.isfinite(data).all():
            raise ValueError("ECG signal must contain only finite values")
        transposed = data.shape[0] == 12 and data.shape[1] != 12
        if transposed:
            data = data.T
        try:
            filtered = signal.sosfiltfilt(self.sos_band, data, axis=0)
            if self.sos_notch is not None:
                filtered = signal.sosfiltfilt(self.sos_notch, filtered, axis=0)
        except ValueError as exc:
            raise ValueError("ECG signal is too short for zero-phase filtering") from exc
        filtered = self.remove_baseline_wander(filtered)
        if not np.isfinite(filtered).all():
            raise ValueError("ECG filtering produced non-finite values")
        return (filtered.T if transposed else filtered).astype(np.float32)

    def remove_baseline_wander(self, signal_data: np.ndarray, window_sec: float = 0.2) -> np.ndarray:
        """Subtract a running median; input is (samples, channels)."""
        window_size = int(self.fs * window_sec)
        if window_size % 2 == 0:
            window_size += 1
        if window_size >= signal_data.shape[0]:
            return signal_data
        kernel_size = min(window_size, 31)
        return np.stack([signal_data[:, ch] - signal.medfilt(signal_data[:, ch], kernel_size=kernel_size)
                         for ch in range(signal_data.shape[1])], axis=1)
