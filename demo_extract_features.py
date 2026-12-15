"""
Demo: Full Pipeline - Read DICOM -> Extract 12-Lead Signal -> Calculate Clinical Features.
"""

from pathlib import Path
from src.dicom_reader import DicomEkgReader
from src.waveform_extractor import Cardio7WaveformExtractor
from src.feature_extractor import ECGFeatureExtractor

def main():
    dicom_dir = Path(__file__).parent / "DiCOM"
    dcm_files = sorted(dicom_dir.glob("*.dcm"))
    
    print("=" * 78)
    print("EKG-GDS-2026: Quantitative Feature Extraction Demo (Phase 3)")
    print(f"Target Directory: {dicom_dir}")
    print(f"Processing {len(dcm_files)} clinical files...")
    print("=" * 78)
    
    reader = DicomEkgReader()
    waveform_extractor = Cardio7WaveformExtractor(target_sampling_rate=100)
    feature_extractor = ECGFeatureExtractor(sampling_rate=100)
    
    for idx, f in enumerate(dcm_files, 1):
        print(f"\n[{idx}/{len(dcm_files)}] Analyzing: {f.name}")
        
        # Step 1: Read DICOM
        ekg_data = reader.read(f)
        
        # Step 2: Extract 12-Lead Signals (mV)
        extracted = waveform_extractor.extract(ekg_data)
        
        # Step 3: Extract Quantitative Clinical Features
        features = feature_extractor.extract_features(
            extracted.array_12lead,
            patient_sex=ekg_data.patient_sex,
            patient_age=ekg_data.patient_age,
            rhythm_lead=extracted.rhythm_lead_ii
        )
        
        print(f"  Patient: {ekg_data.patient_name} ({ekg_data.patient_sex}/{ekg_data.patient_age}y) | ID: {ekg_data.masked_id}")
        print(f"  Device: {ekg_data.manufacturer} {ekg_data.model_name}")
        print(features.summary())
        print(f"  ST Deviations (Selected): I={features.st_deviations_mv['I']:+.2f}mV, II={features.st_deviations_mv['II']:+.2f}mV, V2={features.st_deviations_mv['V2']:+.2f}mV, V5={features.st_deviations_mv['V5']:+.2f}mV")

    print("\n" + "=" * 78)
    print("All clinical DICOM files processed through quantitative feature extraction!")
    print("=" * 78)

if __name__ == "__main__":
    main()
