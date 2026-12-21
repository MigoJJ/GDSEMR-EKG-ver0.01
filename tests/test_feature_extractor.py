"""
Unit tests for ECGPreprocessor and ECGFeatureExtractor in EKG-GDS-2026.
"""

from pathlib import Path
import numpy as np
import pytest

from src.dicom_reader import DicomEkgReader
from src.waveform_extractor import Cardio7WaveformExtractor
from src.preprocessor import ECGPreprocessor
from src.feature_extractor import ECGFeatureExtractor, QuantitativeFeatures
from src.clinical_engine import get_stemi_threshold, evaluate_stemi_criteria


def test_stemi_thresholds_fourth_definition():
    # Men < 40y in V2/V3 -> 0.25 mV
    assert get_stemi_threshold("V2", patient_sex="M", patient_age=35) == 0.25
    assert get_stemi_threshold("V3", patient_sex="M", patient_age=25) == 0.25

    # Men >= 40y in V2/V3 -> 0.20 mV
    assert get_stemi_threshold("V2", patient_sex="M", patient_age=45) == 0.20
    assert get_stemi_threshold("V3", patient_sex="M", patient_age=65) == 0.20

    # Women (all ages) in V2/V3 -> 0.15 mV
    assert get_stemi_threshold("V2", patient_sex="F", patient_age=25) == 0.15
    assert get_stemi_threshold("V3", patient_sex="F", patient_age=75) == 0.15

    # Other leads -> 0.10 mV
    assert get_stemi_threshold("I", patient_sex="M") == 0.10
    assert get_stemi_threshold("II", patient_sex="F") == 0.10
    assert get_stemi_threshold("aVF", patient_sex="M") == 0.10


def test_stemi_criteria_contiguous_and_reciprocal():
    # True Anterior STEMI in V2, V3 with reciprocal depression in II
    st_devs = {"V1": 0.05, "V2": 0.28, "V3": 0.24, "V4": 0.05, "II": -0.08, "aVF": -0.06}
    suspected, leads, region, recip = evaluate_stemi_criteria(st_devs, patient_sex="M", patient_age=50)
    assert suspected is True
    assert region == "ANTERIOR"
    assert "V2" in leads and "V3" in leads
    assert recip is True

    # Non-contiguous isolated single lead elevation -> Should NOT be STEMI
    st_devs_iso = {"V2": 0.25, "I": 0.0, "II": 0.0, "V3": 0.05}
    suspected_iso, _, _, _ = evaluate_stemi_criteria(st_devs_iso, patient_sex="M", patient_age=50)
    assert suspected_iso is False


def test_preprocessor_filtering():
    pre = ECGPreprocessor(sampling_rate=100)
    t = np.linspace(0, 10, 1000)
    clean = np.sin(2 * np.pi * 2.0 * t)  # 2 Hz ECG passband
    noise_drift = 1.5 * np.sin(2 * np.pi * 0.1 * t)  # 0.1 Hz baseline drift
    raw = np.tile(clean + noise_drift, (12, 1))

    filtered = pre.filter_signal(raw)
    assert filtered.shape == (12, 1000)
    # Slow drift should be substantially attenuated
    assert np.std(filtered[0] - clean) < np.std(raw[0] - clean)


def test_preprocessor_sos_rejects_invalid_and_short_signals():
    pre = ECGPreprocessor()
    with pytest.raises(ValueError, match="too short"):
        pre.filter_signal(np.zeros((12, 10)))
    with pytest.raises(ValueError, match="finite"):
        pre.filter_signal(np.full((12, 1000), np.nan))


def test_preprocessor_handles_signal_orientations_equally():
    pre = ECGPreprocessor()
    raw = np.random.default_rng(8).normal(size=(12, 1000))
    np.testing.assert_allclose(pre.filter_signal(raw), pre.filter_signal(raw.T).T)


def test_clinical_feature_extraction_wnl():
    reader = DicomEkgReader()
    wf_ext = Cardio7WaveformExtractor(target_sampling_rate=100)
    feat_ext = ECGFeatureExtractor(sampling_rate=100)

    # Test on Normal ECG file
    wnl_path = Path("/home/migowj/ittia/EKG-GDS-2026/DiCOM/EKGWNL_001.dcm")
    ekg_data = reader.read(wnl_path)
    sig = wf_ext.extract(ekg_data)

    features = feat_ext.extract_features(
        sig.array_12lead,
        patient_sex=ekg_data.patient_sex,
        patient_age=ekg_data.patient_age,
        rhythm_lead=sig.rhythm_lead_ii
    )

    assert isinstance(features, QuantitativeFeatures)
    assert 50.0 <= features.heart_rate_bpm <= 80.0
    assert features.rhythm_regular is True
    assert 120.0 <= features.pr_interval_ms <= 200.0
    assert features.qrs_duration_ms < 140.0
    assert -30.0 <= features.heart_axis_deg <= 90.0
    assert features.heart_axis_category == "Normal Axis"
    assert features.stemi_suspected is False


def test_clinical_feature_extraction_avblock():
    reader = DicomEkgReader()
    wf_ext = Cardio7WaveformExtractor(target_sampling_rate=100)
    feat_ext = ECGFeatureExtractor(sampling_rate=100)

    # Test on 1st degree AV block file
    avb_path = Path("/home/migowj/ittia/EKG-GDS-2026/DiCOM/EKG AVBLOCKI_001.dcm")
    ekg_data = reader.read(avb_path)
    sig = wf_ext.extract(ekg_data)

    features = feat_ext.extract_features(
        sig.array_12lead,
        patient_sex=ekg_data.patient_sex,
        patient_age=ekg_data.patient_age,
        rhythm_lead=sig.rhythm_lead_ii
    )

    # 1st Degree AV block key criteria: PR > 200 ms
    assert features.pr_interval_ms > 200.0
    assert 45.0 <= features.heart_rate_bpm <= 70.0
