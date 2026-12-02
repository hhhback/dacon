# v2 ML/MLOps 재리뷰 및 반영 내역

검토·검증일: 2026-12-03 (한국 시간). 대상: 처음 만든 모듈화 버전의 Python 실행 코드. 원본 노트북의 모델 구조를 보존하면서 시간 순 평가와 실제 추론 경로의 신뢰성을 높이는 데 초점을 맞췄다.

**결과:** 회귀의 기본 실행을 `temporal`로 바꾸고 원본 비교는 `legacy`로 명시했다. 기존 73개 테스트를 유지·조정하고 77개 회귀 방지 테스트를 추가했다. 실제 TensorFlow 포함 총 150개 테스트를 105.287초에 통과했다. 상세 환경·범위는 `VALIDATION.md`를 따른다.

## 1. 평가 결과를 왜곡할 수 있던 문제

| 발견한 문제와 영향 | 반영한 수정 | 구현 및 주요 검증 |
|---|---|---|
| case CV/KFold는 실제 날짜 순서와 무관해 미래 관측으로 과거를 평가할 수 있음 | 전체 case의 실제 타깃 날짜로 expanding split. 같은 날짜는 같은 검증 블록. 최초 warmup은 평가 집계에서 제외 | `splitting.py`; 같은 날짜 묶음·warmup·날짜 단위 gap 테스트 |
| scaler만 fold별로 fit해도 공통 피처·IQR·중앙값·constant mask가 검증 구간을 볼 수 있음 | outer/inner 학습 관측에만 전처리 fit. 저장된 schema·IQR·median·scaler를 검증/추론에 재사용 | `temporal_data.py`, `temporal_stacking.py`; 검증 전용 피처·타깃·미래 값을 바꿔도 학습 상태가 유지되는 테스트 |
| bfill·양방향 보간과 forward 5일 window는 예측 시점 이후의 관측을 사용 | temporal은 case별 ffill 및 학습 median. 당일과 과거만 사용하고 최초 부족분은 가장 이른 관측 반복 | `temporal_windows.py`; 미래 perturbation, case 경계, batch 분할 불변성 테스트 |
| 행수가 같다는 이유만으로 sensor/target을 순서 대응하면 날짜가 틀려도 통과 | sensor day + 명시적 horizon을 타깃 날짜에 join. 모든 출력 타깃의 대응 확인. 과거 context만 있는 날짜는 허용 | `temporal_data.py`; 잘못된 날짜·horizon·history-only 입력 테스트 |
| 분할 경계에서 window가 겹치거나 horizon이 길면 학습 정답이 아직 공개되지 않은 시점으로 평가 가능 | 관측 시작/종료와 타깃 시간을 따로 추적. 학습 타깃이 검증 관측 종료보다 앞서는지 검사. 기본 overlap purge 및 추가 calendar gap | `splitting.py`; 3일 horizon, purge on/off, gap 독립 조건 테스트 |
| 원본 기상 실험은 다음날 실제 날씨를 연결 | temporal은 관측일 또는 명시적 과거 lag의 날씨만 사용. 기상 관측일 전체의 가용 시각을 source interval에 반영 | `temporal_data.py`; D일과 D-1일 결합·날씨 누락·기간 metadata 테스트 |
| clipping/보간한 검증 정답은 원래 rate의 오차를 숨김 | 타깃 변환과 outlier 처리는 각 학습 구간에 한정. outer 검증은 원래 rate로 계산 | `temporal_pipeline.py`, `temporal_stacking.py`; 원래 라벨·fold별 bounds 검증 |
| outer validation으로 epoch/checkpoint까지 선택하면 보고 점수의 독립성이 약해짐 | temporal DL은 고정 epoch. outer 검증은 `fit()`과 callback에 전달하지 않음 | 실제 TF 통합 테스트에서 `validation_data`, EarlyStopping, ModelCheckpoint 미사용 확인 |
| 스태킹의 후보/모델 개수 선택과 최종 평가 데이터가 섞임 | outer 학습 안의 inner 시간 OOF로 후보 선택. inner 마지막 검증 블록으로 선택하고 앞의 covered OOF로 선택용 메타 모델 fit. 선택 후 최종 메타 모델은 모든 covered OOF 사용 | `models/temporal_stacking.py`; OOF warmup NaN, 메타 라벨 범위, inner fit 상태 테스트 |

이 변경은 원본의 정보 사용 방식을 그대로 둔 상태에서 점수만 더 정확하게 표시하는 수정이 아니다. 입력의 시간 방향과 학습 통계 범위를 실제로 바꾸므로 예측값·점수는 v1/legacy와 달라질 수 있다. 모델 아키텍처와 주요 결합 수식은 유지했다.

### 평가와 deployment를 구분

각 outer fold의 RMSE는 그 fold보다 과거인 학습 구간으로 만든 모델의 결과다. 이를 보고한 뒤 전체 학습 데이터로 deployment 모델을 다시 fit하는 것이 기본값이다. 이 모델에는 독립 검증 점수를 붙이지 않는다. `--no-refit-full`을 지정하면 마지막 outer fold가 기본 추론 모델이 된다.

스태킹의 초기 OOF warmup은 예측값을 0으로 채우지 않는다. coverage mask로 제외하며 실제 평가 행 수와 미평가 warmup 수를 저장한다. fold별 예측 평균은 log 공간이 아닌 `expm1` 등 역변환 후 원래 rate 공간에서 수행한다.

## 2. 엣지케이스·예외처리·하드코딩

| 경계 조건 | v2 처리 |
|---|---|
| 동일 행수지만 누락/불규칙 timestamp, 자정이 아닌 시작, subminute 혼입 | temporal에서 완전한 하루와 정확한 cadence 검증; 임의 정렬/패딩 없이 오류 |
| case 중간의 날짜 공백 | 명확한 오류. 최초 context 부족의 반복 패딩과 구분 |
| 숫자 시간, timezone이 섞인 CSV | 암묵적인 epoch 추정/시간대 제거를 금지; 사용자에게 명시적 현지 시간 변환 요구 |
| 공백·빈·중복·BOM 충돌 헤더 | CSV 읽기 단계에서 거절 |
| 잘못된 canonical 38열 위치 해석 | 기본은 이름 기준. `allow_positional_schema=true`일 때만 기존 위치 schema를 허용 |
| 센서 CSV에 `rate` 포함 | 직접적인 타깃 혼입을 막기 위해 거절. 추론 템플릿의 rate는 계속 무시 |
| 대소문자만 다른 case명, Windows 예약 이름, 출력 경로 탈출 | 입력/출력 파일명 검증 및 안전한 basename만 사용 |
| 학습에서 모두 결측인 피처, 추론에 학습 피처가 없음 | 0 채움/추측 없이 피처를 포함한 오류 |
| float64에서는 유한하지만 float32로 바꾸면 Inf | 명시적인 float32 cast 검사. scaler 미적용 경로도 검사 |
| 다차원 prediction flatten으로 잘못된 행 대응 | `(n,)`, `(n,1)`만 허용. 길이·유한성·반올림 overflow 확인 |
| 빈/중복/음수 fold, bool을 정수 인자로 사용, 모순된 config | CLI와 공개 Python API에서 형상/타입/범위를 검사 |
| 학습 날짜가 너무 짧아 outer/inner fold가 비어 있음 | fold 수/평가 목적을 조용히 변경하지 않고 오류 |
| 과거에 대한 추론을 미래 예측으로 오인 | 선택 모델의 마지막 학습 타깃과 예측 시점 검사. 과거 replay는 명시적 flag 필요 |
| 중간 case나 CSV 저장에서 실패 | 제출 전체를 publish하지 않음. 기존 완성 결과는 덮어쓰지 않음 |

기존의 피처 개수 29/31/61, 제출 행수, case 수 58, 고정 fold ID·GPU·절대경로 제거는 유지했다. 원본에 존재하는 `CASE_43`/`TEST_04` 보정 규칙은 실제 데이터 규칙이므로 삭제하지 않고 config에 남겼다. 다른 데이터에서는 JSON으로 해제한다. 설정 가능한 원본 보정과 머신 경로 하드코딩을 구분한다.

`train.py`, `inference.py`는 얇은 진입점이다. 변경을 진입점에 중복 구현하지 않고 `src/cli.py`와 각 공통 모듈로 모았다. argparse 오류는 필요한 인자를 함께 보여준다.

## 3. 메모리·성능 개선과 비용

- 슬라이딩 전체를 5배 복제해 저장하는 대신 `(sample, window)` 인덱스를 만든다. 필요한 batch만 배열로 만들어 TensorFlow에 전달한다. 원본 notebook 배열 재배치와 별도 channel layout을 각각 테스트했다.
- 학습 dataset은 generator와 prefetch 1을 사용한다. batch 순서는 저장된 seed의 RNG로 만든다. 추론 역시 bounded batch로 실행한다.
- `max_tensor_mb`는 일별 float32 배열과 두 개 batch의 예상 메모리를 사전 검사한다. 추론에서 더 큰 batch를 지정해도 예산을 우회하지 못한다.
- 원본 경로와 temporal 경로 모두 추론 센서 CSV를 case별로 읽는다. 이전 case 센서 텐서를 해제하는 것은 weak reference 테스트로 확인했다. 필요한 출력 템플릿과 작은 예측 벡터만 결과 저장까지 유지한다.
- Standard/MinMax는 `partial_fit` 통계를 사용한다. exact median/IQR/RobustScaler는 열 단위 계산으로 큰 전체 피처 concat을 줄인다.
- 모델은 fold별로 순차 실행하며 성공·실패 시 TensorFlow 세션을 정리한다. TensorFlow와 무거운 회귀 패키지는 사용하는 경로에서만 import한다.

**비용과 한계도 있다.** nested stacking과 전체 재학습은 v1보다 학습 횟수가 많다. case별 deep 추론은 모델 가중치를 다시 읽어 I/O가 늘어난다. 학습 시 일별 DataFrame 자체는 메모리에 보유하고 exact quantile 계산도 메모리가 필요하다. TensorFlow 모델·optimizer·activation 메모리는 tensor 예산에 포함되지 않는다. 따라서 완전한 out-of-core 학습이나 프로세스 RAM 상한을 구현했다고 설명하지 않는다. 실제 대회 데이터가 없어 처리량과 최대 RSS 개선 비율은 측정하지 않았다.

## 4. 재현성·artifact 안정성

`manifest.json`에 resolved config, protocol/version, 피처 순서, fold 역할·학습 타깃 범위, deployment ID, 입력 파일과 실행 코드의 SHA-256, 런타임/패키지/seed 관련 환경 및 결과 파일의 크기·해시를 저장한다. 비밀 값이 있을 수 있는 전체 환경변수를 수집하지 않고 필요한 목록만 기록한다. 학습 전후 입력 및 실행 코드 fingerprint가 달라지면 결과 게시를 거절한다.

학습은 별도의 staging 폴더에서 진행하고 완료한 manifest를 마지막에 기록한 뒤 최종 경로로 이동한다. 동시 실행용 lock과 기존 결과 덮어쓰기 방지 검사를 사용한다. 오류 시 staging을 정리하며 원래 빈 출력 폴더도 복구한다. 제출 CSV 역시 원자적인 디렉터리 게시를 사용한다.

추론은 모든 선언된 파일의 크기·체크섬을 먼저 검증한 뒤 joblib/Keras를 로드한다. 파일 참조는 안전한 단일 파일명이며 검증된 manifest에 실제 선언되어 있어야 한다. symlink, 미등록 참조, 손상·누락 파일, 중복 JSON key, NaN JSON을 거절한다. checksum은 손상 탐지이며 악성 pickle 제작자에 대한 인증이 아니다. 신뢰하는 artifact만 사용해야 한다.

temporal에서 deterministic TensorFlow 요청이 기본이며 model별 seed를 고정한다. Python hash seed는 프로세스 시작 시 설정해야 한다. 버전·CPU/GPU·BLAS 차이의 비트 단위 재현은 보장하지 않는다. 중단 학습 resume, 원격 artifact registry, signature 검증과 강제 종료 후 stale lock 자동 회수는 이번 범위에 포함하지 않았다. 완성된 v1 artifact는 자동 마이그레이션하지 않으며 v2로 재학습한다.

## 5. 원본과 변경 파일의 경계

원본 추출 TXT와 `reference/source_manifest.json`을 바이트 그대로 보존했다. 기존 `configs/*.json`, `requirements*.txt`도 변경하지 않았다. 실행 변경은 Python 파일에만 적용했고, 요청한 README 보완과 검토·검증 문서를 추가/갱신했다. `.ipynb` 생성·삭제·수정은 없다. 최초 v1 디렉터리와 ZIP도 별도로 남겨 둔다.

legacy는 기존 계산의 비교·회귀 테스트를 위해 유지했다. 단, 파일명·schema·float32·artifact 검증은 공통 강화가 적용된다. 원본이 실행 불가능했던 부분의 v1 수정까지 되돌리는 모드는 아니므로 과거 제출값의 완전 동일성을 보장하지 않는다.

## 6. 남은 검증 범위와 사용 조건

1. 시간 순 split은 미래 날짜의 평가다. 새 농장/새 case 일반화는 별도 group holdout 또는 외부 데이터 평가가 필요하다.
2. 타깃 날짜와 값의 실제 공개 시각이 다를 수 있다. 현재 계약은 날짜 기반이다. 추가 공개 지연은 gap에 반영해야 한다. 기상 lag 역시 실제 배포 지연에 맞춰야 한다.
3. outer 검증은 코드 내부 모델 선택에서 분리했지만 사용자가 반복 실행의 outer 점수를 보고 하이퍼파라미터를 조정하면 별도 최종 holdout이 필요하다.
4. 원본 데이터·기상 원본·체크포인트가 없어 대회 점수와 과거 예측 일치는 검증하지 않았다. 150개 테스트 통과는 구현과 계약의 검증이며 예측 품질 향상을 뜻하지 않는다.
5. 이미지 입력 구현은 첨부에 없으며 원본 Conv2D를 이미지 모델로 바꾸지 않았다. `neighbors`에 원본에 없는 성장률 산식을 만들지 않았다.
