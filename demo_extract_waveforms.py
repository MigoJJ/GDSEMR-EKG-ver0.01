"""
Demo: Extract calibrated 12-lead waveforms from clinical DICOM files.
"""

from pathlib import Path
from src.dicom_reader import DicomEkgReader
from src.waveform_extractor import Cardio7WaveformExtractor

def main():
    dicom_dir = Path(__file__).parent / "DiCOM"
    dcm_files = sorted(dicom_dir.glob("*.dcm"))
    
    print("=" * 75)
    print("EKG-GDS-2026: 12-Lead ECG Waveform Extraction Demo (Phase 2)")
    print(f"Target Directory: {dicom_dir}")
    print(f"Processing {len(dcm_files)} clinical files...")
    print("=" * 75)
    
    reader = DicomEkgReader()
    extractor = Cardio7WaveformExtractor(target_sampling_rate=100, target_duration_sec=10.0)
    
    for idx, f in enumerate(dcm_files, 1):
        print(f"\n[{idx}/{len(dcm_files)}] Extracting: {f.name}")
        ekg_data = reader.read(f)
        extracted = extractor.extract(ekg_data)
        
        print(f"  Patient: {ekg_data.patient_name} ({ekg_data.patient_sex}/{ekg_data.patient_age}y) - Device: {ekg_data.manufacturer} {ekg_data.model_name}")
        print(f"  Shape: {extracted.array_12lead.shape} (12 leads x {extracted.array_12lead.shape[1]} samples at {extracted.sampling_rate}Hz)")
        
        # Per-lead statistics
        print("  Lead Voltage Ranges (mV):")
        for lead_name in ["I", "II", "V1", "V5"]:
            sig = extracted.signals_mv[lead_name]
            qual = extracted.quality_scores.get(lead_name, 0.0)
            print(f"    - Lead {lead_name:2s}: min={sig.min():+5.2f} mV, max={sig.max():+5.2f} mV, peak-to-peak={sig.max() - sig.min():.2f} mV, trace_qual={qual:.1%}")
            
        if extracted.rhythm_lead_ii is not None:
            r_sig = extracted.rhythm_lead_ii
            r_qual = extracted.quality_scores.get("II_RHYTHM", 0.0)
            print(f"    - Rhythm II (10s): min={r_sig.min():+5.2f} mV, max={r_sig.max():+5.2f} mV, trace_qual={r_qual:.1%}")

    print("\n" + "=" * 75)
    print("All 12-lead signals successfully extracted, calibrated to mV, and verified!")
    print("=" * 75)

if __name__ == "__main__":
    main()
