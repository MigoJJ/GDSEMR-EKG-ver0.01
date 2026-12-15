# EKG-GDS-2026: Clinical 12-Lead EKG AI Reading Assistant

**Version:** 2026.3 (DICOM Reader, Waveform Extractor & Clinical Feature Engine)  
**Status:** Phase 3 Complete (Quantitative Feature Extraction)

`EKG-GDS-2026`은 일차의료기관 및 중소병원 진료 현장의 심전도 검사기(Bionet Cardio7 등)에서 생성된 실제 임상 DICOM 심전도를 정밀하게 읽고 분석하기 위해 새롭게 구축된 2026년형 심전도 AI 판독 보조 시스템입니다.

---

## 1. 지원 및 처리 기능

- **실제 임상 DICOM 파서 (`src/dicom_reader.py`)**:
  - 국내 대표 심전도계 **Bionet Cardio7** Secondary Capture Image DICOM (1024x768 RGB) 완벽 지원
  - Bionet 벤더 호환성 결함(`PhotometricInterpretation` YBR_FULL_422 vs 24-bit RGB) 자동 보정
  - 수치 파형 DICOM (`WaveformSequence 0x5400`) 지원
  - 환자 주민등록번호 기반 성별, 생년월일, 만 나이 자동 계산 및 개인정보(HIPAA) 마스킹 처리

- **12-유도 파형 물리 복원 추출기 (`src/waveform_extractor.py`)**:
  - 6행 2열 구조(사지유도 6개 + 흉부유도 6개) 및 10초 연속 Lead II 리듬 스트립 자동 분리
  - 물리 단위 정밀 교정: $1\text{ mm} = 3.77\text{ px}$, $10\text{ mm} = 1.0\text{ mV}$, $25\text{ mm/sec}$ ($40\text{ ms/mm}$)
  - 파형 품질(Trace Extraction Quality) **93% ~ 98.8%** 달성
  - AI 진단 모델 표준 입력 형상인 `(12, 1000)` (12-Lead 100Hz 10초) 배열로 완벽 변환

- **생체 신호 전처리 및 임상 정량 분석기 (`src/preprocessor.py`, `src/feature_extractor.py`, `src/clinical_engine.py`)**:
  - 제로위상(Zero-phase) 0.5~40Hz 대역통과 필터 및 기저선 흔들림 보정
  - 10초 연속 리듬 스트립 기반 고정밀 심박수(HR) 및 RR 규칙성 판정
  - 정량 간격 측정: PR 간격, QRS 폭, QT/QTc (Bazett, Fridericia)
  - 전두면 QRS 전기축(Frontal Axis Angle & Category)
  - 좌심실비대(LVH) 판정: Sokolow-Lyon 전압 및 Cornell 전압 기준
  - 4차 심근경색 만국 정의(Fourth Universal Definition of MI) 기반 STEMI/인접유도/상반하강 판정

---

## 2. 프로젝트 구조

```text
/home/migowj/ittia/EKG-GDS-2026/
├── DiCOM/                              # 실제 임상 심전도 DICOM 파일 (Bionet Cardio7)
│   ├── EKG AVBLOCKI_001.dcm           # 1도 방실차단 (PR=240ms, HR=57.6bpm)
│   ├── EKGICBBB_001.dcm               # 불완전 각차단 (QRS=130ms, HR=75.9bpm)
│   ├── EKGLVH_001.dcm                 # 좌심실비대 의심 (HR=132.1bpm)
│   └── EKGWNL_001.dcm                 # 정상 심전도 (PR=170ms, HR=61.4bpm, Axis=+10°)
├── src/
│   ├── __init__.py
│   ├── dicom_reader.py                 # 핵심 DicomEkgReader 및 DicomEkgData 모델
│   ├── waveform_extractor.py           # 12-유도 파형 물리 복원 추출기
│   ├── preprocessor.py                 # 제로위상 필터 및 기저선 보정기
│   ├── clinical_engine.py              # 4차 만국 정의 STEMI 및 KCD 규칙 엔진
│   ├── feature_extractor.py            # HR, PR, QRS, QTc, 축, LVH, ST 분석기
│   └── utils/
│       ├── __init__.py
│       └── patient_utils.py            # 환자 나이/성별 계산 및 마스킹 유틸
├── tests/
│   ├── __init__.py
│   ├── test_dicom_reader.py            # DICOM 리더 단위 테스트
│   ├── test_waveform_extractor.py      # 파형 추출기 단위 테스트
│   └── test_feature_extractor.py       # 임상 특징 추출기 단위 테스트
├── demo_read_dicom.py                  # DICOM 메타데이터 검증 데모
├── demo_extract_waveforms.py           # 12-유도 전압 신호 추출 검증 데모
├── demo_extract_features.py            # 전체 정량 분석 파이프라인 검증 데모
├── requirements.txt                    # 의존성 목록
└── README.md
```

---

## 3. 빠른 시작 (Quick Start)

### 전체 분석 파이프라인 데모 실행
```bash
cd /home/migowj/ittia/EKG-GDS-2026
.venv/bin/python demo_extract_features.py
```

### 전체 자동화 테스트 실행 (12개 전 항목 Pass)
```bash
cd /home/migowj/ittia/EKG-GDS-2026
.venv/bin/pytest tests/ -v
```

---

## 4. 단계별 로드맵

- [x] **1단계**: 실제 임상 DICOM EKG 리더 및 데이터 구조화 (완료)
- [x] **2단계**: Bionet Cardio7 이미지 내 12-유도 곡선 추출 및 신호(mV/ms) 물리 복원 (완료)
- [x] **3단계**: 신호 필터링, 정량적 심전도 간격(HR, PR, QRS, QTc, 축, LVH) 측정 엔진 결합 (완료)
- [ ] **4단계**: 1D-ResNet18 ONNX 진단 모델 및 KCD-10 진단 분류기 결합
- [ ] **5단계**: Ollama LLM 소견서 생성 및 경량 REST API 서비스 구축
