"""
EKG-GDS-2026: Clinical DICOM ECG Reader.

Robust reader for hospital 12-lead ECG DICOM files supporting:
1. Secondary Capture Image Storage (e.g. Bionet Cardio7, GE, Philips) with vendor quirk patching.
2. 12-Lead ECG Waveform Storage (WaveformSequence 0x5400).
"""

from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional, List, Dict, Any, Union
import logging
import numpy as np
import pydicom

from .utils.patient_utils import parse_korean_resident_id, mask_patient_id

logger = logging.getLogger(__name__)


@dataclass
class DicomEkgData:
    """Structured clinical data extracted from an ECG DICOM file."""
    file_path: str
    patient_name: str
    patient_id: str
    masked_id: str
    patient_sex: str
    patient_age: Optional[int]
    birth_date: Optional[date]
    study_date: Optional[str]
    manufacturer: str
    model_name: str
    modality: str
    sop_class_uid: str
    is_waveform: bool = False
    is_image: bool = False
    pixel_array: Optional[np.ndarray] = None
    signal: Optional[np.ndarray] = None  # (leads, samples) in mV
    sampling_rate: Optional[int] = None
    leads: List[str] = field(default_factory=lambda: [
        "I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"
    ])
    metadata: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        """Return a human-readable summary of the extracted ECG data."""
        kind = "Waveform" if self.is_waveform else ("Secondary Capture Image" if self.is_image else "Unknown")
        return (
            f"DICOM ECG Summary:\n"
            f"  - File: {Path(self.file_path).name}\n"
            f"  - Modality: {self.modality} ({kind})\n"
            f"  - Device: {self.manufacturer} {self.model_name}\n"
            f"  - Study Date: {self.study_date}\n"
            f"  - Patient: {self.patient_name} (ID: {self.masked_id}, Sex: {self.patient_sex}, Age: {self.patient_age}y)\n"
            f"  - Data Shape: {self.pixel_array.shape if self.pixel_array is not None else (self.signal.shape if self.signal is not None else 'None')}"
        )


class DicomEkgReader:
    """Reader for clinical 12-lead ECG DICOM files."""

    def __init__(self):
        pass

    def read(self, dicom_path: Union[str, Path]) -> DicomEkgData:
        """
        Parse and extract ECG data from a DICOM file.

        Args:
            dicom_path: Path to DICOM file (.dcm)

        Returns:
            DicomEkgData instance
        """
        path = Path(dicom_path)
        if not path.is_file():
            raise FileNotFoundError(f"DICOM file not found: {dicom_path}")

        try:
            ds = pydicom.dcmread(path)
        except Exception as e:
            raise ValueError(f"Failed to read DICOM file '{path.name}': {e}")

        # Basic metadata
        patient_name = str(getattr(ds, "PatientName", "ANONYMOUS")).strip()
        patient_id = str(getattr(ds, "PatientID", "UNKNOWN")).strip()
        patient_sex = str(getattr(ds, "PatientSex", "U")).strip().upper()
        study_date = str(getattr(ds, "StudyDate", "")).strip()
        manufacturer = str(getattr(ds, "Manufacturer", "Unknown")).strip()
        model_name = str(getattr(ds, "ManufacturerModelName", "Unknown")).strip()
        modality = str(getattr(ds, "Modality", "EC")).strip()
        sop_class = str(getattr(ds, "SOPClassUID", "")).strip()

        # Parse study date for age calculation
        ref_date = None
        if study_date and len(study_date) == 8:
            try:
                ref_date = datetime.strptime(study_date, "%Y%m%d").date()
            except ValueError:
                ref_date = None

        # Parse Korean Resident ID if available
        birth_date, parsed_sex, calc_age = parse_korean_resident_id(patient_id, reference_date=ref_date)
        if (not patient_sex or patient_sex == "U") and parsed_sex:
            patient_sex = parsed_sex

        patient_age = getattr(ds, "PatientAge", None)
        if patient_age and str(patient_age).endswith("Y"):
            try:
                patient_age = int(str(patient_age)[:-1])
            except ValueError:
                patient_age = calc_age
        else:
            patient_age = calc_age

        masked_id = mask_patient_id(patient_id)

        # 1. Check for Waveform Sequence (0x5400)
        is_waveform = False
        signal = None
        sampling_rate = None

        if hasattr(ds, "WaveformSequence") and len(ds.WaveformSequence) > 0:
            is_waveform = True
            wf = ds.WaveformSequence[0]
            num_channels = int(getattr(wf, "NumberOfWaveformChannels", 12))
            num_samples = int(getattr(wf, "NumberOfWaveformSamples", 0))
            sampling_rate = int(getattr(wf, "SamplingFrequency", 500))

            if hasattr(wf, "WaveformData") and num_samples > 0:
                raw_data = np.frombuffer(wf.WaveformData, dtype=np.int16)
                if len(raw_data) == num_channels * num_samples:
                    signal = raw_data.reshape((num_samples, num_channels)).T.astype(np.float32)

                    # Apply Channel Sensitivity if available
                    if hasattr(wf, "ChannelInformation"):
                        for ch_idx, ch in enumerate(wf.ChannelInformation):
                            sens = getattr(ch, "ChannelSensitivity", None)
                            if sens is not None:
                                signal[ch_idx] *= float(sens)

        # 2. Check for Secondary Capture Image (PixelData)
        is_image = False
        pixel_array = None

        if hasattr(ds, "PixelData"):
            # Vendor Quirk Fix: Bionet Cardio7 sets 'YBR_FULL_422' but writes full uncompressed RGB
            rows = getattr(ds, "Rows", 0)
            cols = getattr(ds, "Columns", 0)
            samples_per_pixel = getattr(ds, "SamplesPerPixel", 1)

            if getattr(ds, "PhotometricInterpretation", "") == "YBR_FULL_422":
                if len(ds.PixelData) == rows * cols * 3:
                    logger.info("Auto-patching Bionet Cardio7 DICOM PhotometricInterpretation: YBR_FULL_422 -> RGB")
                    ds.PhotometricInterpretation = "RGB"

            try:
                pixel_array = ds.pixel_array
                is_image = True
            except Exception as e:
                logger.warning(f"Could not decode pixel_array directly: {e}. Attempting raw buffer fallback.")
                if len(ds.PixelData) == rows * cols * 3:
                    pixel_array = np.frombuffer(ds.PixelData, dtype=np.uint8).reshape((rows, cols, 3))
                    is_image = True

        return DicomEkgData(
            file_path=str(path.absolute()),
            patient_name=patient_name,
            patient_id=patient_id,
            masked_id=masked_id,
            patient_sex=patient_sex,
            patient_age=patient_age,
            birth_date=birth_date,
            study_date=study_date,
            manufacturer=manufacturer,
            model_name=model_name,
            modality=modality,
            sop_class_uid=sop_class,
            is_waveform=is_waveform,
            is_image=is_image,
            pixel_array=pixel_array,
            signal=signal,
            sampling_rate=sampling_rate,
            metadata={
                "Rows": getattr(ds, "Rows", None),
                "Columns": getattr(ds, "Columns", None),
                "PhotometricInterpretation": getattr(ds, "PhotometricInterpretation", None),
            }
        )
