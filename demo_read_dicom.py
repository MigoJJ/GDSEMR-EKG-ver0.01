"""
Demo: Inspect and read clinical DICOM files in EKG-GDS-2026.
"""

from pathlib import Path
from src.dicom_reader import DicomEkgReader

def main():
    dicom_dir = Path(__file__).parent / "DiCOM"
    dcm_files = sorted(dicom_dir.glob("*.dcm"))
    
    print("=" * 70)
    print(f"EKG-GDS-2026: Clinical DICOM Reader Demo")
    print(f"Target Directory: {dicom_dir}")
    print(f"Found {len(dcm_files)} DICOM files")
    print("=" * 70)
    
    reader = DicomEkgReader()
    
    for idx, f in enumerate(dcm_files, 1):
        print(f"\n[{idx}/{len(dcm_files)}] Reading: {f.name}")
        data = reader.read(f)
        print(data.summary())
        print(f"    - Korean ID Analysis: BirthDate={data.birth_date}, Age={data.patient_age}y, Sex={data.patient_sex}")
        if data.is_image:
            print(f"    - Image Resolution: {data.pixel_array.shape[1]}x{data.pixel_array.shape[0]} (RGB)")
            print(f"    - Pixel Value Range: min={data.pixel_array.min()}, max={data.pixel_array.max()}")
        elif data.is_waveform:
            print(f"    - Waveform Channels: {data.signal.shape[0]} leads, {data.signal.shape[1]} samples")
            print(f"    - Sampling Rate: {data.sampling_rate} Hz")
            
    print("\n" + "=" * 70)
    print("All clinical DICOM files parsed successfully with zero errors!")
    print("=" * 70)

if __name__ == "__main__":
    main()
