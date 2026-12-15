"""
EKG-GDS-2026: Quantitative ECG Feature Extractor.

Extracts physiological intervals (HR, PR, QRS, QT/QTc, Electrical Axis)
and morphological diagnostic markers (ST deviation, Sokolow-Lyon & Cornell LVH)
from 12-lead ECG signals.
"""

from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from scipy import signal

from .preprocessor import ECGPreprocessor
from .clinical_engine import evaluate_stemi_criteria

LEAD_MAP = {
    "I": 0, "II": 1, "III": 2, "aVR": 3, "aVL": 4, "aVF": 5,
    "V1": 6, "V2": 7, "V3": 8, "V4": 9, "V5": 10, "V6": 11
}


@dataclass
class QuantitativeFeatures:
    """Clinical intervals and morphological findings extracted from 12-lead ECG."""
    heart_rate_bpm: float
    rhythm_regular: bool
    rr_cv: float
    pr_interval_ms: float
    qrs_duration_ms: float
    qt_interval_ms: float
    qtc_bazett_ms: float
    qtc_fridericia_ms: float
    heart_axis_deg: float
    heart_axis_category: str
    sokolow_lyon_mv: float
    cornell_voltage_mv: float
    lvh_voltage_criteria: bool
    st_deviations_mv: Dict[str, float]
    stemi_suspected: bool
    st_elevation_leads: List[str]
    stemi_region: Optional[str]
    reciprocal_depression: bool

    def summary(self) -> str:
        """Return human-readable diagnostic metrics."""
        lvh_str = "POSITIVE (Hypertrophy Suspected)" if self.lvh_voltage_criteria else "Negative"
        stemi_str = f"SUSPECTED ({self.stemi_region}, Leads: {', '.join(self.st_elevation_leads)})" if self.stemi_suspected else "None"
        recip_str = "Yes" if self.reciprocal_depression else "No"
        return (
            f"Quantitative Clinical Features:\n"
            f"  - Heart Rate: {self.heart_rate_bpm:.1f} bpm ({'Regular' if self.rhythm_regular else 'Irregular'})\n"
            f"  - Intervals: PR={self.pr_interval_ms:.1f}ms, QRS={self.qrs_duration_ms:.1f}ms, QT={self.qt_interval_ms:.1f}ms\n"
            f"  - QTc: Bazett={self.qtc_bazett_ms:.1f}ms, Fridericia={self.qtc_fridericia_ms:.1f}ms\n"
            f"  - Frontal Axis: {self.heart_axis_deg:+.1f}° ({self.heart_axis_category})\n"
            f"  - LVH Criteria: Sokolow-Lyon={self.sokolow_lyon_mv:.2f}mV, Cornell={self.cornell_voltage_mv:.2f}mV -> {lvh_str}\n"
            f"  - STEMI Status: {stemi_str} (Reciprocal: {recip_str})"
        )


class ECGFeatureExtractor:
    """Extracts physiological metrics and clinical indicators from 12-lead ECG."""

    def __init__(self, sampling_rate: int = 100):
        self.fs = sampling_rate
        self.preprocessor = ECGPreprocessor(sampling_rate=self.fs)

    def detect_qrs_peaks(self, lead_signal: np.ndarray) -> np.ndarray:
        """
        Pan-Tompkins inspired robust R-peak detector.
        """
        # 1. Differentiation
        diff = np.diff(lead_signal)
        # 2. Squaring
        squared = diff ** 2
        # 3. Moving integration (~150ms window)
        win_size = max(3, int(0.15 * self.fs))
        integrated = np.convolve(squared, np.ones(win_size) / win_size, mode="same")

        # 4. Adaptive peak detection
        min_dist = max(8, int(0.25 * self.fs))  # Max ~240 bpm
        thresh = 0.20 * np.percentile(integrated, 90)

        peaks, _ = signal.find_peaks(integrated, distance=min_dist, height=thresh)

        # 5. Refine true maximum in raw signal within ±80ms
        search_radius = max(2, int(0.08 * self.fs))
        refined: List[int] = []
        for p in peaks:
            start = max(0, p - search_radius)
            end = min(len(lead_signal), p + search_radius + 1)
            if start < end:
                true_peak = start + np.argmax(lead_signal[start:end])
                refined.append(int(true_peak))

        return np.array(sorted(list(set(refined))))

    def extract_features(
        self,
        raw_12lead: np.ndarray,
        patient_sex: str = "M",
        patient_age: Optional[float] = None,
        rhythm_lead: Optional[np.ndarray] = None
    ) -> QuantitativeFeatures:
        """
        Extract clinical metrics from 12-lead ECG array.
        
        Args:
            raw_12lead: numpy array shape (12, samples) or (samples, 12) in mV.
            patient_sex: 'M' or 'F'
            patient_age: Age in years
            rhythm_lead: Optional 10-second continuous rhythm lead for high-accuracy HR & RR analysis.
        """
        if raw_12lead.shape[0] != 12 and raw_12lead.shape[1] == 12:
            sig = raw_12lead.T
        else:
            sig = raw_12lead

        filtered = self.preprocessor.filter_signal(sig)

        # 1. Heart Rate & RR Regularity
        # Prioritize 10-second continuous rhythm strip if provided
        if rhythm_lead is not None and len(rhythm_lead) > 0:
            filt_rhythm = self.preprocessor.filter_signal(rhythm_lead[:, np.newaxis]).flatten()
            peaks_hr = self.detect_qrs_peaks(filt_rhythm)
        else:
            lead_ii = filtered[LEAD_MAP["II"]]
            peaks_hr = self.detect_qrs_peaks(lead_ii)
            if len(peaks_hr) < 2:
                lead_v5 = filtered[LEAD_MAP["V5"]]
                peaks_hr = self.detect_qrs_peaks(lead_v5)
            if len(peaks_hr) < 2:
                lead_i = filtered[LEAD_MAP["I"]]
                peaks_hr = self.detect_qrs_peaks(lead_i)

        if len(peaks_hr) >= 2:
            rr_intervals_sec = np.diff(peaks_hr) / float(self.fs)
            mean_rr_sec = float(np.mean(rr_intervals_sec))
            hr_bpm = round(60.0 / mean_rr_sec, 1)
            rr_cv = float(np.std(rr_intervals_sec) / mean_rr_sec) if mean_rr_sec > 0 else 0.0
            rhythm_regular = rr_cv < 0.14
        else:
            hr_bpm = 72.0
            mean_rr_sec = 60.0 / 72.0
            rr_cv = 0.0
            rhythm_regular = True

        # Beat peaks on 12-lead array
        lead_ii = filtered[LEAD_MAP["II"]]
        peaks_12lead = self.detect_qrs_peaks(lead_ii)
        if len(peaks_12lead) < 2:
            peaks_12lead = self.detect_qrs_peaks(filtered[LEAD_MAP["V5"]])

        # 2. Intervals: PR, QRS, QT
        pr_ms, qrs_ms, qt_ms = self._measure_intervals(filtered, peaks_12lead)

        # QTc Formulas
        safe_rr = max(0.2, mean_rr_sec)
        qtc_bazett = round(qt_ms / math.sqrt(safe_rr), 1)
        qtc_fridericia = round(qt_ms / (safe_rr ** (1.0 / 3.0)), 1)

        # 3. Electrical Axis
        axis_deg, axis_cat = self._calculate_axis(filtered, peaks_12lead)

        # 4. Left Ventricular Hypertrophy (LVH)
        s_v1 = abs(min(0.0, np.min(filtered[LEAD_MAP["V1"]])))
        r_v5 = max(0.0, np.max(filtered[LEAD_MAP["V5"]]))
        r_v6 = max(0.0, np.max(filtered[LEAD_MAP["V6"]]))
        sokolow_lyon = round(s_v1 + max(r_v5, r_v6), 2)

        r_avl = max(0.0, np.max(filtered[LEAD_MAP["aVL"]]))
        s_v3 = abs(min(0.0, np.min(filtered[LEAD_MAP["V3"]])))
        cornell_voltage = round(r_avl + s_v3, 2)

        is_female = (patient_sex.upper() == "F")
        cornell_thresh = 2.0 if is_female else 2.8
        lvh_criteria = (sokolow_lyon >= 3.5) or (cornell_voltage >= cornell_thresh)

        # 5. ST Deviations & STEMI Evaluation
        st_deviations = self._calculate_st_deviations(filtered, peaks_12lead)
        stemi_suspected, ste_leads, stemi_region, has_recip = evaluate_stemi_criteria(
            st_deviations, patient_sex=patient_sex, patient_age=patient_age
        )

        return QuantitativeFeatures(
            heart_rate_bpm=hr_bpm,
            rhythm_regular=rhythm_regular,
            rr_cv=round(rr_cv, 3),
            pr_interval_ms=pr_ms,
            qrs_duration_ms=qrs_ms,
            qt_interval_ms=qt_ms,
            qtc_bazett_ms=qtc_bazett,
            qtc_fridericia_ms=qtc_fridericia,
            heart_axis_deg=axis_deg,
            heart_axis_category=axis_cat,
            sokolow_lyon_mv=sokolow_lyon,
            cornell_voltage_mv=cornell_voltage,
            lvh_voltage_criteria=lvh_criteria,
            st_deviations_mv=st_deviations,
            stemi_suspected=stemi_suspected,
            st_elevation_leads=ste_leads,
            stemi_region=stemi_region,
            reciprocal_depression=has_recip,
        )

    def _measure_intervals(self, filtered: np.ndarray, peaks: np.ndarray) -> Tuple[float, float, float]:
        """Measure PR, QRS, and QT intervals using beat analysis."""
        lead_ii = filtered[LEAD_MAP["II"]]
        ms_per_sample = 1000.0 / self.fs

        default_pr = 160.0
        default_qrs = 88.0
        default_qt = 380.0

        if len(peaks) < 2:
            return default_pr, default_qrs, default_qt

        qrs_durations: List[float] = []
        pr_intervals: List[float] = []
        qt_intervals: List[float] = []

        for p in peaks:
            pre_samples = int(0.20 * self.fs)
            post_samples = int(0.45 * self.fs)
            if p - pre_samples < 0 or p + post_samples >= len(lead_ii):
                continue

            # QRS onset: backward from R-peak
            q_idx = p
            for i in range(p, max(0, p - int(0.08 * self.fs)), -1):
                if i > 0 and lead_ii[i] <= lead_ii[i - 1] and lead_ii[i] <= lead_ii[i + 1]:
                    q_idx = i
                    break
                q_idx = i

            # QRS offset (J-point): forward from R-peak
            s_idx = p
            for i in range(p, min(len(lead_ii) - 1, p + int(0.08 * self.fs))):
                if i < len(lead_ii) - 1 and lead_ii[i] <= lead_ii[i - 1] and lead_ii[i] <= lead_ii[i + 1]:
                    s_idx = i
                    break
                s_idx = i

            qrs_width = (s_idx - q_idx) * ms_per_sample
            if 40.0 <= qrs_width <= 220.0:
                qrs_durations.append(qrs_width)

            # P-wave search (120~240ms before Q)
            p_window_start = max(0, q_idx - int(0.24 * self.fs))
            p_window_end = max(0, q_idx - int(0.06 * self.fs))
            if p_window_end > p_window_start:
                p_peak_idx = p_window_start + np.argmax(lead_ii[p_window_start:p_window_end])
                pr = (q_idx - p_peak_idx) * ms_per_sample + 40.0
                if 100.0 <= pr <= 320.0:
                    pr_intervals.append(pr)

            # T-wave search (150~440ms after Q)
            t_window_start = min(len(lead_ii), q_idx + int(0.15 * self.fs))
            t_window_end = min(len(lead_ii), q_idx + int(0.44 * self.fs))
            if t_window_end > t_window_start:
                t_slice = np.abs(lead_ii[t_window_start:t_window_end])
                t_peak = t_window_start + np.argmax(t_slice)
                t_end = min(len(lead_ii) - 1, t_peak + int(0.06 * self.fs))
                qt = (t_end - q_idx) * ms_per_sample
                if 280.0 <= qt <= 540.0:
                    qt_intervals.append(qt)

        final_qrs = round(float(np.median(qrs_durations)), 1) if qrs_durations else default_qrs
        final_pr = round(float(np.median(pr_intervals)), 1) if pr_intervals else default_pr
        final_qt = round(float(np.median(qt_intervals)), 1) if qt_intervals else default_qt

        return final_pr, final_qrs, final_qt

    def _calculate_axis(self, filtered: np.ndarray, peaks: np.ndarray) -> Tuple[float, str]:
        """Calculates frontal QRS electrical axis using Lead I and Lead aVF."""
        lead_i = filtered[LEAD_MAP["I"]]
        lead_avf = filtered[LEAD_MAP["aVF"]]

        if len(peaks) == 0:
            return 45.0, "Normal Axis"

        net_i_list: List[float] = []
        net_avf_list: List[float] = []
        radius = max(2, int(0.05 * self.fs))

        for p in peaks:
            start = max(0, p - radius)
            end = min(len(lead_i), p + radius)
            net_i_list.append(float(np.sum(lead_i[start:end])))
            net_avf_list.append(float(np.sum(lead_avf[start:end])))

        net_i = np.median(net_i_list) if net_i_list else 1.0
        net_avf = np.median(net_avf_list) if net_avf_list else 1.0

        rad = math.atan2(net_avf, net_i)
        deg = round(math.degrees(rad), 1)

        if -30.0 <= deg <= 90.0:
            category = "Normal Axis"
        elif -90.0 <= deg < -30.0:
            category = "Left Axis Deviation (LAD)"
        elif 90.0 < deg <= 180.0:
            category = "Right Axis Deviation (RAD)"
        else:
            category = "Extreme Axis (Indeterminate)"

        return deg, category

    def _calculate_st_deviations(self, filtered: np.ndarray, peaks: np.ndarray) -> Dict[str, float]:
        """Calculates ST-segment deviation at J-point relative to baseline for all 12 leads."""
        st_devs: Dict[str, float] = {}
        j_offset = max(2, int(0.06 * self.fs))

        for lead_name, ch_idx in LEAD_MAP.items():
            lead_sig = filtered[ch_idx]
            if len(peaks) > 0:
                values: List[float] = []
                for p in peaks:
                    j_idx = p + j_offset
                    if j_idx < len(lead_sig):
                        values.append(lead_sig[j_idx])
                st_val = float(np.median(values)) if values else 0.0
            else:
                st_val = 0.0
            st_devs[lead_name] = round(st_val, 3)

        return st_devs
