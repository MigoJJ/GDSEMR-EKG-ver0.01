"""
Demo: DICOM -> 12-lead signal -> features -> rules (4th UD STEMI) + Multi-Scale 1D CNN + SE + BiGRU ONNX report.

Usage:
  .venv/bin/python demo_diagnose.py                       # uses models/ekg_multiscale_se_bigru_v2_fp32.onnx if present
  .venv/bin/python demo_diagnose.py --export-placeholder  # write an UNTRAINED model, then run
  .venv/bin/python demo_diagnose.py --model path/to.onnx
"""

import argparse
from pathlib import Path

from src.dicom_reader import DicomEkgReader
from src.waveform_extractor import Cardio7WaveformExtractor
from src.feature_extractor import ECGFeatureExtractor
from src.diagnostic_pipeline import DiagnosticPipeline
from src.models.onnx_classifier import export_onnx, DIAGNOSIS_CLASSES
from src.models.multiscale_cnn import MultiScaleSEBiGRU

ROOT = Path(__file__).parent
DEFAULT_MODEL = ROOT / "models" / "ekg_multiscale_se_bigru_v2_fp32.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--export-placeholder", action="store_true",
                        help="Export an untrained (random-weight) MultiScaleSEBiGRU to --model first.")
    args = parser.parse_args()

    if args.export_placeholder:
        export_onnx(MultiScaleSEBiGRU(num_classes=len(DIAGNOSIS_CLASSES)), args.model, trained=False)
        print(f"Exported UNTRAINED placeholder model: {args.model}")

    dcm_files = sorted((ROOT / "DiCOM").glob("*.dcm"))
    reader = DicomEkgReader()
    waveform_extractor = Cardio7WaveformExtractor(target_sampling_rate=100)
    feature_extractor = ECGFeatureExtractor(sampling_rate=100)
    pipeline = DiagnosticPipeline(onnx_path=args.model)

    print("=" * 78)
    print("EKG-GDS-2026: Rules (4th UD STEMI) + Multi-Scale 1D CNN + SE + BiGRU ONNX Diagnostic Report (Phase 4)")
    print("=" * 78)

    for idx, f in enumerate(dcm_files, 1):
        print(f"\n[{idx}/{len(dcm_files)}] {f.name}")
        ekg = reader.read(f)
        extracted = waveform_extractor.extract(ekg)
        features = feature_extractor.extract_features(
            extracted.array_12lead,
            patient_sex=ekg.patient_sex,
            patient_age=ekg.patient_age,
            rhythm_lead=extracted.rhythm_lead_ii,
        )
        report = pipeline.run(
            features,
            extracted.array_12lead,
            patient_sex=ekg.patient_sex,
            patient_age=ekg.patient_age,
        )
        print(f"  Patient: {ekg.patient_sex}/{ekg.patient_age}y | HR={features.heart_rate_bpm} bpm, PR={features.pr_interval_ms} ms")
        print(report.summary())

    print("\n" + "=" * 78)


if __name__ == "__main__":
    main()
