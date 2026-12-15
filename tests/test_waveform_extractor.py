"""
Unit tests for Cardio7WaveformExtractor in EKG-GDS-2026.
"""

from pathlib import Path
import numpy as np
import pytest

from src.dicom_reader import DicomEkgReader
from src.waveform_extractor import Cardio7WaveformExtractor, ExtractedEkgSignal


@pytest.fixture
def sample_dicom_path():
    return Path("/home/migowj/ittia/EKG-GDS-2026/DiCOM/EKGWNL_001.dcm")


def test_extractor_initialization():
    extractor = Cardio7WaveformExtractor(target_sampling_rate=100, target_duration_sec=10.0)
    assert extractor.fs == 100
    assert extractor.duration == 10.0
    assert extractor.num_target_samples == 1000


def test_extract_from_clinical_dicom(sample_dicom_path):
    reader = DicomEkgReader()
    extractor = Cardio7WaveformExtractor(target_sampling_rate=100, target_duration_sec=10.0)

    ekg_data = reader.read(sample_dicom_path)
    extracted = extractor.extract(ekg_data)

    assert isinstance(extracted, ExtractedEkgSignal)
    assert len(extracted.leads) == 12
    assert extracted.array_12lead.shape == (12, 1000)
    assert extracted.sampling_rate == 100
    assert extracted.duration_sec == 10.0

    # Ensure voltages are physiologically reasonable (-3.0 mV to +5.0 mV)
    assert extracted.array_12lead.min() >= -3.0
    assert extracted.array_12lead.max() <= 5.0

    # Lead quality checks
    for lead in extracted.leads:
        assert lead in extracted.signals_mv
        sig = extracted.signals_mv[lead]
        assert len(sig) == 1000
        qual = extracted.quality_scores[lead]
        assert qual > 0.85, f"Extraction quality for {lead} too low: {qual:.2f}"

    # Extended Lead II check
    assert extracted.rhythm_lead_ii is not None
    assert len(extracted.rhythm_lead_ii) == 1000
    assert extracted.quality_scores["II_RHYTHM"] > 0.85


def test_extract_all_4_clinical_files():
    reader = DicomEkgReader()
    extractor = Cardio7WaveformExtractor(target_sampling_rate=100, target_duration_sec=10.0)
    dicom_dir = Path("/home/migowj/ittia/EKG-GDS-2026/DiCOM")

    for fpath in sorted(dicom_dir.glob("*.dcm")):
        ekg_data = reader.read(fpath)
        extracted = extractor.extract(ekg_data)

        assert extracted.array_12lead.shape == (12, 1000)
        assert not np.isnan(extracted.array_12lead).any(), f"NaN found in {fpath.name}"
        assert not np.isinf(extracted.array_12lead).any(), f"Inf found in {fpath.name}"

        # Average quality must be above 90%
        avg_qual = np.mean(list(extracted.quality_scores.values()))
        assert avg_qual >= 0.90, f"Average quality in {fpath.name} was {avg_qual:.1%}"
