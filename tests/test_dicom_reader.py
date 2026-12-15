"""
Unit tests for DicomEkgReader in EKG-GDS-2026.
"""

from pathlib import Path
import pytest
from src.dicom_reader import DicomEkgReader, DicomEkgData
from src.utils.patient_utils import parse_korean_resident_id, mask_patient_id


def test_patient_id_parsing():
    # 1953 female
    bdate, sex, age = parse_korean_resident_id("530308-2006515")
    assert sex == "F"
    assert bdate.year == 1953
    assert bdate.month == 3
    assert bdate.day == 8
    assert age > 70

    # 1976 male
    bdate, sex, age = parse_korean_resident_id("760604-1324018")
    assert sex == "M"
    assert bdate.year == 1976
    assert bdate.month == 6
    assert bdate.day == 4
    assert age > 45


def test_mask_patient_id():
    masked = mask_patient_id("530308-2006515")
    assert masked.startswith("530308-2")
    assert "*" in masked
    assert len(masked) == 14


def test_clinical_dicom_files_exist():
    dicom_dir = Path("/home/migowj/ittia/EKG-GDS-2026/DiCOM")
    assert dicom_dir.exists()
    files = list(dicom_dir.glob("*.dcm"))
    assert len(files) == 4


def test_read_all_clinical_dicoms():
    reader = DicomEkgReader()
    dicom_dir = Path("/home/migowj/ittia/EKG-GDS-2026/DiCOM")

    expected_files = [
        ("EKG AVBLOCKI_001.dcm", "F", 73),
        ("EKGICBBB_001.dcm", "F", 81),
        ("EKGLVH_001.dcm", "M", 50),
        ("EKGWNL_001.dcm", "F", 77),
    ]

    for fname, exp_sex, exp_age in expected_files:
        fpath = dicom_dir / fname
        assert fpath.exists(), f"File {fname} does not exist"
        data = reader.read(fpath)

        assert isinstance(data, DicomEkgData)
        assert data.manufacturer == "Bionet Co., Ltd."
        assert data.model_name == "Cardio7"
        assert data.is_image is True
        assert data.pixel_array is not None
        assert data.pixel_array.shape == (768, 1024, 3)
        assert data.patient_sex == exp_sex
        assert data.patient_age == exp_age
        assert "*" in data.masked_id
