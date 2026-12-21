# EKG-GDS-2026 프로젝트 & Kaggle 노트북 심층 종합 리뷰

본 문서는 프로젝트 전체 아키텍처(`src/`), 임상 의사결정 파이프라인(`diagnostic_pipeline.py`, `clinical_engine.py`), 그리고 모델 학습/검증용 Kaggle 노트북(`01_prepare.ipynb`, `02_train.ipynb`, `03_evaluate.ipynb`)을 포괄적으로 분석한 기술 검토 보고서입니다.

---

## 1. 아키텍처 개요 및 핵심 설계 원칙

```text
[Bionet Cardio7 DICOM / Image] ───► [dicom_reader.py]
                                          │
                                          ▼
                               [waveform_extractor.py] (12-Lead 복원)
                                          │
                 ┌────────────────────────┴────────────────────────┐
                 ▼                                                 ▼
       [feature_extractor.py]                             [preprocessor.py]
      (HR, PR, QRS, Axis, LVH)                         (0.5~40Hz SOS Bandpass + Median)
                 │                                                 │
                 ▼                                                 ▼
        [clinical_engine.py]                             [onnx_classifier.py]
      (4th Universal Def. STEMI)                   (MultiScale 1D CNN + SE + BiGRU)
                 │                                                 │
                 └────────────────────────┬────────────────────────┘
                                          ▼
                             [diagnostic_pipeline.py]
                      - STEMI 판정: 규칙 엔진 독점
                      - 43개 다중 라벨 AI 보조 판독
                      - AI vs Rule 불일치(Discordance) 경보
```

### 아키텍처 강점
1. **임상 결정의 결정론적 분리 (Rule-Engine Supremacy)**:
   - 생명을 위협하는 급성 심근경색(STEMI) 판정은 4차 만국 정의(Fourth Universal Definition) 기반의 규칙 엔진(`assess_stemi`)이 단독으로 담당합니다.
   - AI 모델은 STEMI 여부를 설정하거나 해제할 수 없으며 오직 보조적 다중 라벨 소견만 제공하도록 설계되어, 블랙박스 딥러닝 모델의 위음성(False Negative)으로 인한 의료 사고를 원천 방지합니다.
2. **불일치 감지 (Discordance Checking)**:
   - AI 판독(예: LVH, 1도 방실차단)과 정량적 신호 규칙(Sokolow-Lyon/Cornell 전압 기준, PR 간격 > 200ms)이 다를 경우 `alerts`에 경보를 발생시켜 의사가 재검토하도록 유도합니다.
3. **전처리 버전 엄격 추적 (`PREPROCESSING_VERSION`)**:
   - `sos_bandpass_median_v1` 문자열이 캐시(`ptbxl_100hz.npz`), 학습 체크포인트(`best.pt`), ONNX 사이드카(`*.json`)에 모두 기록되어, 전처리 변경 시 묵시적 불일치로 인한 오작동을 차단합니다.
4. **철저한 테스트 커버리지**:
   - 62개 단위/통합 테스트가 작성되어 있으며 전 항목 통과(100% Pass) 상태입니다.

---

## 2. Kaggle 노트북 심층 검토

### 2.1 `01_prepare.ipynb` (PTB-XL 캐시 생성)

- **역할**: PTB-XL 100Hz 원본 WFDB 신호를 로드하여 추론과 동일한 `ECGPreprocessor`로 필터링한 후 `ptbxl_100hz.npz` (float16) 및 `label_map.json`을 생성.
- **주요 설계 및 장점**:
  - `find_one()` 유틸을 통해 Kaggle 입력 경로(`/kaggle/input/**/`)에서 `ptbxl_database.csv`와 저장소 경로를 자동 감지하며, 중복 매칭 시 명시적 환경 변수(`REPO_DIR`, `PTBXL_DIR`)를 요구하여 경로 혼선을 방지합니다.
  - `CLINICAL_REVIEW_DONE = False` 가드가 적용되어 있어 임상의의 라벨 검토 승인 없이 실수로 데이터가 생성되는 것을 막습니다.
  - 진단 코드가 없고 NORM도 아닌 리듬/형태 전용 기록은 `excluded_no_label`로 명확히 제외합니다.
- **주의 및 개선 사항**:
  - **진행 상황 로깅(Progress indicator) 부재**: 약 21,800건의 WFDB 파일을 읽고 12채널 필터링하는 작업은 CPU에서 약 3~5분이 소요됩니다. 반복문 내 `tqdm` 또는 주기적 출력(예: 매 2,000건마다 print)이 없어 Kaggle 환경에서 노트북이 멈춘 것으로 오인될 수 있습니다.

---

### 2.2 `02_train.ipynb` (MultiScale SE BiGRU 다중 라벨 학습)

- **역할**: 캐시된 float16 데이터를 로드하여 `MultiScaleSEBiGRU` 모델을 학습.
- **주요 설계 및 장점**:
  - **경량화된 모델 파라미터 (약 201만 개)**: 초기 1D-ResNet18(약 1,850만 개) 대비 파라미터 수를 1/9 수준으로 줄여, PTB-XL 훈련 데이터(~17,000건)에 대한 과적합 위험을 크게 완화했습니다.
  - **클래스 불균형 제어**: `build_pos_weight(max_weight=15.0)`을 통해 극소수 희귀 클래스의 손실 가중치 폭발을 방지합니다.
  - **세션 중단 복구 지원**: 매 에폭 `last.pt`를 저장하며, `RESUME_DIR`을 지정하면 이전 세션의 가중치를 이어받아 학습할 수 있습니다.
  - **메모리 안정성**: `num_workers=0`으로 설정되어 Kaggle 환경의 공유 메모리(`/dev/shm`) 고갈 및 멀티프로세싱 메모리 복사 버그를 방지합니다.
- **주의 및 개선 사항**:
  - **데이터 증강 불일치**:
    - `02_train.ipynb`가 사용하는 `EcgDataset`은 전체 진폭 스케일링(`0.8~1.2`)과 가우시안 노이즈만 적용합니다.
    - 반면 `src/data/ptbxl.py`의 `PTBXL100HzDataset`에는 리드별 진폭 불균형(`lead_scale: 0.95~1.05`)과 시간축 이동(`max_shift_samples=30`)이 구현되어 있습니다.
    - 실제 Cardio7 스캔 이미지와의 도메인 차이를 극복하려면 `EcgDataset`에도 리드별 불균형 및 기저선 변동 증강을 반영하는 것이 바람직합니다.
  - **체크포인트 복구 시 Early Stopping 카운터 초기화**:
    - `fit()` 함수는 `start_epoch`, `best`, `history`는 복구하지만 `bad_epochs` 변수는 항상 `0`으로 초기화됩니다. 중단 전 5번 연속 개선이 없었더라도 재개 시 다시 8번의 기회가 주어지므로 실제 patience가 늘어날 수 있습니다.

---

### 2.3 `03_evaluate.ipynb` (검증/평가, 임계값 결정 및 ONNX 내보내기)

- **역할**: 검증 Fold 9에서 F1 극대화 임계값을 도출(`thresholds.json`)하고, 독립 테스트 Fold 10에서 1,000회 부트스트랩 AUROC를 산출하며, ONNX fp32/fp16 모델을 내보냅니다.
- **주요 설계 및 장점**:
  - **안전 가드 (`TRAINED = False`)**: 검토 없이 모델이 배포되는 것을 막기 위해 수동 확인 후 `TRAINED = True`로 전환하도록 설계되었습니다.
  - **희귀 클래스 평가 신뢰도 보장**: 테스트 양성 사례가 20건 미만인 클래스는 `reportable: false`로 플래그를 설정하여 신뢰할 수 없는 지표의 왜곡 해석을 방지합니다.
  - **수치적 정합성 검증**: PyTorch 모델과 ONNX fp32 추론 결과 간 차이가 `1e-3` 미만임을 `assert`로 강제 검증합니다.
- **주의 및 개선 사항**:
  - **Fold 9 이중 사용에 따른 Validation 낙관적 편향**:
    - `02_train.ipynb`에서 검증 Fold 9의 AUROC로 `best.pt`를 선택하고, `03_evaluate.ipynb`에서 동일한 Fold 9로 최적 F1 임계값을 찾습니다.
    - 따라서 검증 세트의 F1 점수는 실제보다 낙관적(over-optimistic)일 수 있습니다. (다행히 테스트 Fold 10 평가는 온전히 보존되어 있습니다.)
  - **산출된 `thresholds.json`의 런타임 미반영 (핵심)**:
    - `03_evaluate.ipynb`가 클래스별 임계값을 계산하여 `thresholds.json`에 저장하지만, 현재 `DiagnosticPipeline`과 `EkgOnnxClassifier`는 이를 로드하지 않고 하드코딩된 `MODEL_PROB_ALERT = 0.50`을 사용하고 있습니다.

---

## 3. 핵심 임상·도메인 과제 (가장 중요한 발견점)

### 과제 1: `waveform_extractor.py`의 시간축 2.3배 팽창 (Time-Stretching) 이슈
- **현상**:
  - Bionet Cardio7 이미지(1024x768)의 사지유도(좌측)와 흉부유도(우측)는 각각 약 410픽셀 폭입니다.
  - 물리 규격($3.77\text{ px/mm}$, $25\text{ mm/sec}$)에 따르면 410픽셀은 약 **4.35초** 분량입니다.
  - 현재 `Cardio7WaveformExtractor._resample_signal`은 이 4.35초 신호를 목표 샘플 수인 **1,000 샘플(10.0초 @ 100Hz)**로 리샘플링(선형 보간)하고 있습니다.
- **영향**:
  - 신호가 시간축으로 약 **2.3배 ($10.0 / 4.35$) 강제로 늘어납니다**.
  - 심박수(HR)는 $1 / 2.3$로 느려지고, QRS 파 폭 및 PR 간격은 2.3배 넓어지게 왜곡됩니다.
  - PTB-XL(실제 10초 신호, 100Hz)로 학습된 딥러닝 모델에 이 늘어난 신호가 입력되면, 파형의 주기와 형태가 전혀 맞지 않아 오진단 위험이 매우 큽니다.
- **권장 해결책**:
  1. 리샘플링 시 시간축 길이를 임의로 늘리지 않고, 실제 물리 샘플링 레이트(100Hz 기준 4.35초 = 435 샘플)를 유지한 뒤 뒷부분을 0으로 패딩(Zero-padding)하거나,
  2. Bionet Cardio7의 6x2 출력이 실제로는 각 채널당 5초/2.5초 기록인지 장비 출력 모드를 명확히 확인한 후, 시간축 보정을 표준 10초 스케일에 맞추어야 합니다.

---

## 4. 코드 수준 세부 권장 사항 요약

| 구분 | 대상 파일 / 위치 | 현재 상태 | 개선 권장 내용 | 우선순위 |
| :--- | :--- | :--- | :--- | :---: |
| **도메인** | `src/waveform_extractor.py` | 4.35s 유도 신호를 10s (1000pt)로 선형 스트레칭 | 실제 초당 샘플 수 유지 및 패딩/정렬 적용 | **최상 (P0)** |
| **파이프라인** | `src/diagnostic_pipeline.py` | `MODEL_PROB_ALERT = 0.50` 고정값 사용 | `thresholds.json`이 존재할 경우 클래스별 임계값 로드 적용 | **상 (P1)** |
| **데이터 증강**| `src/models/dataset.py` | 전체 스케일 및 단순 노이즈만 적용 | `ptbxl.py`의 리드별 스케일 및 shift 증강 반영 | **중 (P2)** |
| **노트북 UX** | `kaggle/01_prepare.ipynb` | 캐시 생성 중 진행률 표시 없음 | `tqdm` 또는 chunk 단위 로그 출력 추가 | **중 (P2)** |
| **학습 복구** | `src/models/train.py` | `last.pt` 로드 시 `bad_epochs`가 0으로 리셋 | 체크포인트 딕셔너리에 `bad_epochs` 저장/복원 | **하 (P3)** |
| **라이브러리**| `src/data/ptbxl.py` | `wfdb.rdrecord` 사용 (v4.0+ deprecation) | `wfdb.read_record`로 교체 권고 | **하 (P3)** |

---

## 5. 결론 및 향후 진행 가이드

1. **프로젝트 완성도**:
   - 아키텍처적 측면(의료 규칙과 AI의 역할 분담, 불일치 검증, ONNX fp32/fp16 내보내기, CI 단위 테스트)은 엔터프라이즈 임상 소프트웨어 수준으로 매우 견고하게 구성되어 있습니다.
2. **Kaggle 실행 전 필수 체크**:
   - `01_prepare.ipynb` 실행 시: 임상의 검토 완료 후 `CLINICAL_REVIEW_DONE = True` 설정 필요.
   - `02_train.ipynb` 실행 시: GPU 가속기 켜기 확인.
   - `03_evaluate.ipynb` 실행 시: 산출 지표 검토 후 `TRAINED = True` 전환 후 ONNX 파일 확정.
3. **다음 단계 제안**:
   - Kaggle에서 모델을 학습하기 전에 `waveform_extractor.py`의 시간축 리샘플링 로직을 바로잡아야, 모델 학습 후 실제 Bionet Cardio7 DICOM 이미지 테스트 시 정상적인 추론 결과를 기대할 수 있습니다.
