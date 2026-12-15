"""
EKG-GDS-2026: ECG Signal Preprocessing Module.

Applies zero-phase bandpass filtering (0.5 - 40 Hz), 60 Hz notch filtering,
and baseline wander correction across all 12 leads.
"""

from __future__ import annotations
import numpy as np
from scipy import signal
import logging

logger = logging.getLogger(__name__)


class ECGPreprocessor:
    """Zero-phase digital filter and baseline correction pipeline for multi-lead ECG signals."""

    def __init__(
        self,
        sampling_rate: int = 100,
        lowcut: float = 0.5,
        highcut: float = 40.0,
        notch_freq: float = 60.0,
        filter_order: int = 3,
    ):
        self.fs = sampling_rate
        self.lowcut = lowcut
        self.highcut = highcut
        self.notch_freq = notch_freq
        self.filter_order = filter_order

        # Design Butterworth bandpass filter coefficients
        nyquist = 0.5 * self.fs
        safe_highcut = min(self.highcut, nyquist - 1.0)
        low = self.lowcut / nyquist
        high = safe_highcut / nyquist

        self.b_band, self.a_band = signal.butter(
            self.filter_order, [low, high], btype="bandpass"
        )

        # Design IIR Notch filter (only if notch_freq < Nyquist)
        if self.notch_freq < nyquist:
            self.b_notch, self.a_notch = signal.iirnotch(
                w0=self.notch_freq, Q=30.0, fs=self.fs
            )
        else:
            self.b_notch, self.a_notch = None, None

    def filter_signal(self, raw_signal: np.ndarray) -> np.ndarray:
        """
        Applies zero-phase bandpass and notch filtering.
        
        Args:
            raw_signal: numpy array shape (12, samples) or (samples, 12) in mV.
            
        Returns:
            filtered_signal: shape matching input, filtered in mV scale.
        """
        transposed = False
        if raw_signal.shape[0] == 12 and raw_signal.shape[1] != 12:
            # Shape is (12, samples), transpose to (samples, 12) for processing
            data = raw_signal.T
            transposed = True
        else:
            data = raw_signal

        samples, channels = data.shape
        filtered = np.zeros_like(data, dtype=np.float64)
        padlen = min(samples - 1, 3 * self.filter_order)

        for ch in range(channels):
            ch_data = data[:, ch].astype(np.float64)

            # 1. Bandpass filter
            try:
                ch_filtered = signal.filtfilt(
                    self.b_band, self.a_band, ch_data, padlen=padlen
                )
            except Exception as e:
                logger.warning(f"Bandpass failed on ch {ch}: {e}")
                ch_filtered = ch_data

            # 2. Notch filter
            if self.b_notch is not None and self.a_notch is not None:
                try:
                    ch_filtered = signal.filtfilt(
                        self.b_notch, self.a_notch, ch_filtered, padlen=padlen
                    )
                except Exception:
                    pass

            filtered[:, ch] = ch_filtered

        # 3. Correct remaining slow baseline drift
        filtered = self.remove_baseline_wander(filtered)

        return filtered.T.astype(np.float32) if transposed else filtered.astype(np.float32)

    def remove_baseline_wander(self, signal_data: np.ndarray, window_sec: float = 0.2) -> np.ndarray:
        """
        Removes baseline wander by subtracting local running median trend.
        """
        window_size = int(self.fs * window_sec)
        if window_size % 2 == 0:
            window_size += 1

        if window_size >= signal_data.shape[0]:
            return signal_data

        corrected = np.zeros_like(signal_data)
        kernel_size = min(window_size, 31)

        for ch in range(signal_data.shape[1]):
            trend = signal.medfilt(signal_data[:, ch], kernel_size=kernel_size)
            corrected[:, ch] = signal_data[:, ch] - trend

        return corrected
