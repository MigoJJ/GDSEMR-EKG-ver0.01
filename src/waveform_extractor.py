"""
EKG-GDS-2026: 12-Lead Waveform Extractor for Bionet Cardio7 DICOM Images.

Extracts calibrated 1D voltage signals (mV) across all 12 leads:
- Limb Leads (I, II, III, aVR, aVL, aVF)
- Chest Leads (V1, V2, V3, V4, V5, V6)
- Extended Lead II Rhythm Strip (10-second continuous)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import scipy.interpolate
import logging

from .dicom_reader import DicomEkgData

logger = logging.getLogger(__name__)


@dataclass
class ExtractedEkgSignal:
    """Quantitative 12-lead ECG signal extracted from DICOM image."""
    leads: List[str]
    signals_mv: Dict[str, np.ndarray]  # Lead name -> 1D array in mV
    array_12lead: np.ndarray          # Shape: (12, num_samples) in mV
    sampling_rate: int                # e.g., 100 or 500 Hz
    duration_sec: float               # e.g., 5.0 or 10.0 seconds
    rhythm_lead_ii: Optional[np.ndarray] = None  # Full 10-second Lead II in mV
    quality_scores: Dict[str, float] = field(default_factory=dict)  # Lead name -> valid ratio (0~1)

    def summary(self) -> str:
        """Summary of extracted signal dimensions and quality."""
        qual_avg = np.mean(list(self.quality_scores.values())) if self.quality_scores else 0.0
        r_lead_info = f", Rhythm Lead II: {len(self.rhythm_lead_ii)} pts" if self.rhythm_lead_ii is not None else ""
        return (
            f"Extracted ECG Signal:\n"
            f"  - Leads: {', '.join(self.leads)}\n"
            f"  - 12-Lead Array Shape: {self.array_12lead.shape} ({self.duration_sec}s @ {self.sampling_rate}Hz)\n"
            f"  - Average Extraction Quality: {qual_avg:.1%}{r_lead_info}\n"
            f"  - Voltage Range (mV): min={self.array_12lead.min():.2f}, max={self.array_12lead.max():.2f}"
        )


class Cardio7WaveformExtractor:
    """
    Extracts calibrated 12-lead ECG signals from Bionet Cardio7 1024x768 DICOM images.
    
    Layout specifications:
    - 6 Rows x 2 Columns layout:
      Left Col:  I, II, III, aVR, aVL, aVF (0.0s ~ 5.0s)
      Right Col: V1, V2, V3, V4, V5, V6    (5.0s ~ 10.0s)
    - Row 7: Extended Lead II rhythm strip (0.0s ~ 10.0s)
    - Physical Calibration: 1 mm ~ 3.77 px, 1 mm = 0.1 mV (10 mm/mV), 25 mm/sec (40 ms/mm)
    """

    # Grid & Physical Calibration Constants for Bionet Cardio7 1024x768
    PIXELS_PER_MM = 3.77
    MV_PER_MM = 0.1
    MS_PER_MM = 40.0
    MV_PER_PIXEL = MV_PER_MM / PIXELS_PER_MM   # ~ 0.0265 mV / pixel
    MS_PER_PIXEL = MS_PER_MM / PIXELS_PER_MM   # ~ 10.61 ms / pixel

    # ROI Coordinates (Y-ranges, X-ranges)
    ROW_SPECS = [
        ("I",   "V1", (95,  175), 133),
        ("II",  "V2", (190, 270), 231),
        ("III", "V3", (285, 365), 327),
        ("aVR", "V4", (380, 460), 421),
        ("aVL", "V5", (475, 555), 516),
        ("aVF", "V6", (570, 650), 612),
    ]

    RHYTHM_ROW_SPEC = ("II_RHYTHM", (660, 740), 706)

    # Column Horizontal Bounds
    LEFT_COL_X = (75, 485)     # ~410 pixels (~4.35s)
    RIGHT_COL_X = (535, 945)   # ~410 pixels
    RHYTHM_COL_X = (75, 945)   # ~870 pixels (~9.2s)

    STANDARD_12_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    def __init__(self, target_sampling_rate: int = 100, target_duration_sec: float = 10.0):
        """
        Initialize the waveform extractor.
        
        Args:
            target_sampling_rate: Output sampling rate (Hz), standard 100 or 500 Hz.
            target_duration_sec: Output duration (seconds), standard 10.0 seconds.
        """
        self.fs = target_sampling_rate
        self.duration = target_duration_sec
        self.num_target_samples = int(self.fs * self.duration)

    def extract(self, ecg_data: DicomEkgData) -> ExtractedEkgSignal:
        """
        Extract 12-lead quantitative signals from DicomEkgData.
        
        Args:
            ecg_data: DicomEkgData containing pixel_array or signal.
            
        Returns:
            ExtractedEkgSignal with calibrated numpy arrays.
        """
        if ecg_data.is_waveform and ecg_data.signal is not None:
            # Already a digital waveform
            return self._wrap_waveform(ecg_data)

        if not ecg_data.is_image or ecg_data.pixel_array is None:
            raise ValueError("DicomEkgData contains neither pixel_array nor waveform signal.")

        # Extract Luminance (Y) channel
        if ecg_data.pixel_array.ndim == 3:
            y_img = ecg_data.pixel_array[:, :, 0]
        else:
            y_img = ecg_data.pixel_array

        signals_mv: Dict[str, np.ndarray] = {}
        quality_scores: Dict[str, float] = {}

        # 1. Extract 6 Limb Leads (Left Column) and 6 Chest Leads (Right Column)
        for left_name, right_name, (y_min, y_max), expected_base in self.ROW_SPECS:
            # Left lead
            sig_l, qual_l = self._extract_roi_signal(
                y_img, y_min, y_max, self.LEFT_COL_X[0], self.LEFT_COL_X[1], expected_base
            )
            signals_mv[left_name] = sig_l
            quality_scores[left_name] = qual_l

            # Right lead
            sig_r, qual_r = self._extract_roi_signal(
                y_img, y_min, y_max, self.RIGHT_COL_X[0], self.RIGHT_COL_X[1], expected_base
            )
            signals_mv[right_name] = sig_r
            quality_scores[right_name] = qual_r

        # 2. Extract Extended Lead II Rhythm Strip (Bottom)
        _, (ry_min, ry_max), r_expected_base = self.RHYTHM_ROW_SPEC
        rhythm_lead_ii, rhythm_qual = self._extract_roi_signal(
            y_img, ry_min, ry_max, self.RHYTHM_COL_X[0], self.RHYTHM_COL_X[1], r_expected_base
        )
        quality_scores["II_RHYTHM"] = rhythm_qual

        # 3. Assemble unified 12-lead array (12, num_target_samples)
        # Resample each lead to target length (num_target_samples)
        array_12lead = np.zeros((12, self.num_target_samples), dtype=np.float32)

        for idx, lead_name in enumerate(self.STANDARD_12_LEADS):
            raw_sig = signals_mv[lead_name]
            resampled = self._resample_signal(raw_sig, self.num_target_samples)
            array_12lead[idx, :] = resampled
            signals_mv[lead_name] = resampled

        # Also resample rhythm lead II
        rhythm_resampled = self._resample_signal(rhythm_lead_ii, self.num_target_samples)

        return ExtractedEkgSignal(
            leads=list(self.STANDARD_12_LEADS),
            signals_mv=signals_mv,
            array_12lead=array_12lead,
            sampling_rate=self.fs,
            duration_sec=self.duration,
            rhythm_lead_ii=rhythm_resampled,
            quality_scores=quality_scores,
        )

    def _extract_roi_signal(
        self, y_img: np.ndarray, y_min: int, y_max: int, x_min: int, x_max: int, expected_base: int
    ) -> Tuple[np.ndarray, float]:
        """
        Extract 1D voltage signal from a specified lead ROI.
        
        Returns:
            (signal_mv, quality_score)
        """
        roi = y_img[y_min:y_max, x_min:x_max]
        h, w = roi.shape

        # Identify dark pixels (ECG trace: Y < 120)
        trace_mask = (roi < 120)

        raw_y_positions = np.full(w, np.nan, dtype=np.float64)
        for col in range(w):
            dark_rows = np.where(trace_mask[:, col])[0]
            if len(dark_rows) > 0:
                # Center of trace line
                raw_y_positions[col] = np.median(dark_rows)

        valid_count = np.sum(~np.isnan(raw_y_positions))
        quality = valid_count / w if w > 0 else 0.0

        # Interpolate missing points (e.g. text/gap)
        if valid_count >= 10:
            valid_x = np.where(~np.isnan(raw_y_positions))[0]
            valid_y = raw_y_positions[valid_x]
            interp_func = scipy.interpolate.interp1d(
                valid_x, valid_y, kind="linear", bounds_error=False, fill_value="extrapolate"
            )
            full_y = interp_func(np.arange(w))
        else:
            # Fallback flatline at expected baseline offset
            full_y = np.full(w, expected_base - y_min, dtype=np.float64)

        # Estimate baseline (isoelectric line)
        # Use median or robust mode of the signal as 0 mV reference
        baseline_offset = np.median(full_y)

        # Convert to mV: positive Y in image is downwards, so invert sign
        # V(t) = -(Y(t) - Baseline) * MV_PER_PIXEL
        signal_mv = - (full_y - baseline_offset) * self.MV_PER_PIXEL

        # Remove sudden step outliers (e.g. from intersecting text)
        signal_mv = self._smooth_outliers(signal_mv)

        return signal_mv.astype(np.float32), float(quality)

    def _smooth_outliers(self, sig: np.ndarray) -> np.ndarray:
        """Replace isolated huge spikes with local median filter."""
        diff = np.abs(np.diff(sig, prepend=sig[0]))
        # A jump of > 1.5 mV between consecutive 10ms pixels is non-physiological artifact
        outliers = np.where(diff > 1.5)[0]
        smoothed = sig.copy()
        for idx in outliers:
            start = max(0, idx - 3)
            end = min(len(sig), idx + 4)
            smoothed[idx] = np.median(sig[start:end])
        return smoothed

    def _resample_signal(self, sig: np.ndarray, target_len: int) -> np.ndarray:
        """Resample a 1D signal to exactly target_len points using linear interpolation."""
        if len(sig) == target_len:
            return sig
        x_orig = np.linspace(0, 1, len(sig))
        x_new = np.linspace(0, 1, target_len)
        return np.interp(x_new, x_orig, sig).astype(np.float32)

    def _wrap_waveform(self, ecg_data: DicomEkgData) -> ExtractedEkgSignal:
        """Wrap existing digital waveform into ExtractedEkgSignal."""
        sig = ecg_data.signal
        if sig.shape[0] != 12:
            sig = np.pad(sig, ((0, max(0, 12 - sig.shape[0])), (0, 0)))[:12]

        fs = ecg_data.sampling_rate or 100
        target_samples = int(fs * self.duration)
        array_12lead = np.zeros((12, target_samples), dtype=np.float32)
        signals_mv = {}
        for i, lead in enumerate(self.STANDARD_12_LEADS):
            resampled = self._resample_signal(sig[i], target_samples)
            array_12lead[i] = resampled
            signals_mv[lead] = resampled

        return ExtractedEkgSignal(
            leads=list(self.STANDARD_12_LEADS),
            signals_mv=signals_mv,
            array_12lead=array_12lead,
            sampling_rate=fs,
            duration_sec=self.duration,
            quality_scores={l: 1.0 for l in self.STANDARD_12_LEADS},
        )
