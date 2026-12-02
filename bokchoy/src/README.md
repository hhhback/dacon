# Bokchoy 생육 예측 — 개선 버전 v2

`hhhback/dacon/bokchoy`의 실제 코드 추출본에 포함된 8개 노트북을 `src/`, `train.py`, `inference.py`로 통합한 프로젝트다. v2는 시간 순 검증, 학습 구간에 한정한 전처리, 과거 방향 window, 저장 파일 검증과 단위 테스트를 추가한다. 중복 노트북의 모델 구조는 공통 모듈로 유지한다.

**기존 저장소의 원본 `.ipynb`는 그대로 둔다.** 이번 첨부는 `.ipynb` 자체가 아닌 코드 추출 TXT였으므로 노트북을 재생성하지 않았다. `reference/dacon_bokchoy_actual_code.txt`와 출처 manifest는 최초 제공본 그대로다. 실행 Python 코드에는 Colab 마운트, 사용자별 절대경로, notebook magic, 셸 설치 셀이 없다.

첨부 코드의 Conv2D는 **센서 시계열 × 피처 × 일별 window**를 처리한다. 사진 입력·이미지 전처리 모델은 첨부에 없으므로 추가하지 않았다. `neighbors` 역시 성장률 회귀가 아닌 원본의 유사 case 검색 기능이다.

## 1. v2의 기본 동작과 원본 재현 모드

회귀 실험은 이제 `--protocol temporal`이 기본이다. 원본의 검증 방식과 미래 방향 window를 비교할 때는 `--protocol legacy`를 명시한다. 모델의 층 구성, log1p/expm1, 두 종류의 stacking 결합식은 보존하면서 검증 및 입력 가용성 규칙을 분리했다.

| 항목 | `temporal` — v2 기본 | `legacy` — 원본 비교용 |
|---|---|---|
| 검증 분할 | 실제 날짜의 expanding window; 같은 날짜의 모든 case를 같은 검증 구간에 배치 | 원본 preset의 case CV 또는 KFold |
| 전처리 학습 | 각 outer/inner 학습 구간의 피처·IQR·median·scaler만 사용 | 원본의 전체 학습 전처리; `scaling_scope=fold`는 scaler 범위만 변경 |
| 결측값 | case 안의 과거 값으로 ffill; 선행 결측은 학습 median | preset의 bfill/interpolation/ffill |
| 5일 window | 당일과 과거 4일; 초기 부족분은 최초 관측 반복 | 당일과 이후 4일; 원본 remainder 수식 |
| 기상 데이터 | 관측일 또는 지정한 과거 일자의 관측값 | 원본처럼 센서 날짜 +1일의 관측값 |
| DL 모델 선택 | 고정 epoch; outer 검증을 callback/early stopping에 사용하지 않음 | 원본의 validation 기반 callback |
| 스태킹 선택 | outer 학습 구간 안의 inner 시간 분할 | 원본 holdout/OOF 방식 |
| 기본 추론 모델 | 평가 후 전체 학습 데이터로 다시 fit한 deployment 모델 | 저장된 DL fold의 평균 |

`temporal`에서 `missing=ffill`, `scaling_scope=fold`, `window_scope=case`, `cv_mode=temporal`과 충돌하는 설정은 오류다. 회귀가 아닌 `neighbors`는 기본적으로 `legacy`로 실행한다. 전체 변경 근거와 남은 제약은 [REVIEW.md](REVIEW.md), 원본 계산 대응은 [SOURCE_MAP.md](SOURCE_MAP.md)에 있다.

## 2. 파일과 실험 구성

```text
bokchoy/
  train.py                         # 학습 CLI
  inference.py                     # 독립 추론 CLI
  src/
    config.py, cli.py               # preset, 설정 검증, 인자
    data.py                         # CSV·시간·스키마·제출 검증
    preprocessing.py, targets.py    # 원본 전처리와 타깃 변환
    windows.py                      # 원본 forward window
    temporal_data.py                # 날짜 정렬과 train-only 전처리
    splitting.py                    # 시간 분할, gap, overlap purge
    temporal_windows.py             # 과거 window와 batch 생성
    temporal_pipeline.py            # 시간 순 학습·평가·최종 재학습
    pipeline.py, artifacts.py       # 실행, 원자적 저장, 체크섬·출처
    models/deep.py                  # Conv1D, TextCNN1D/2D, BiLSTM
    models/stacking.py              # 원본 28종 후보와 stacking
    models/temporal_stacking.py     # nested 시간 분할 stacking
    neighbors.py                   # case 내적 검색
  configs/                         # 기존 JSON preset, 변경 없음
  tests/                           # 단위·합성 데이터 통합 테스트
  reference/                       # 제공된 원본 추출본, 변경 없음
  README.md, REVIEW.md, VALIDATION.md, SOURCE_MAP.md
  requirements*.txt                # 기존 의존성 파일, 변경 없음
```

| `--experiment` | 원본 대응 | 보존한 주요 구조 |
|---|---|---|
| `tutorial` | `01_tutorial.ipynb` | 일별 중앙값, 기본 모델 OOF 열 연결 → LinearRegression |
| `baseline` | `02_baseline.ipynb` | 5단 Conv1D + BN/ReLU + GAP, scaler 미적용 |
| `dl` | `DL_approach.ipynb` | TextCNN1D, StandardScaler, log1p 타깃 |
| `sliding` | `DL_approach_sliding.ipynb` | 5일 센서 배열, 10/20/30 커널의 TextCNN2D |
| `sliding_weather` | `DL_approach_sliding_v0.ipynb` | 외부 기상·계절 특성, 5일 TextCNN1D, 타깃 하한 clipping |
| `y_log` | `DL_approach_y_log.ipynb` | 센서 IQR 3, day/minute rank, BiLSTM128 두 층 + Dropout 0.1 |
| `flow_stacking` | `flow_stacking.ipynb` | 일평균·day rank, 선택 모델 OOF 평균 1열 → LinearRegression |
| `neighbors` | `knn.ipynb` | 상위 타깃 일부 제외, case 평균, RobustScaler, 정규화 없는 내적 |

## 3. 설치

Python 3.10~3.12를 대상으로 한다. 실제 검증 환경은 Python 3.12.16이며 패키지 버전과 실행 결과는 [VALIDATION.md](VALIDATION.md)에 기록했다. 프로젝트 루트 `bokchoy`에서 실행한다.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1

# TensorFlow 실험
python -m pip install -r requirements-deep.txt

# 전통 ML 일부 후보 또는 유사 case 검색만 필요할 때
# python -m pip install -r requirements.txt

# 원본 28종 후보 + TensorFlow 전체
# python -m pip install -r requirements-full.txt
```

TensorFlow, XGBoost, LightGBM, CatBoost는 사용하는 경로에서만 import한다. 요청한 후보의 의존성이 없으면 명확한 오류를 내며 조용히 제외하지 않는다. 고정 GPU 번호는 제거했고 tabular 모델은 CPU 설정을 사용한다. W&B 로그인은 필요 없다.

## 4. 데이터 계약

```text
open/
  train_input/CASE_01.csv ...
  train_target/CASE_01.csv ...
  test_input/TEST_01.csv ...
  test_target/TEST_01.csv ...       # 제출 템플릿
```

입력과 타깃/템플릿은 동일한 파일 stem으로 대응한다. 대소문자만 다른 이름, 위험한 파일명, 짝이 없는 case, 중복/빈 CSV 헤더, 중복/역순 시간은 거절한다. 기본 인코딩은 `utf-8-sig`이며 `--encoding cp949`로 변경할 수 있다.

- 학습 타깃은 `시간`, `rate` 열을 가지며 날짜당 한 행, 유한한 수치여야 한다.
- 추론 템플릿은 `시간` 열이 필요하다. `rate`는 없어도 되며 기존 값은 피처나 예측에 사용하지 않는다. 추가 열·시간 문자열·행 순서를 출력에 보존한다.
- 센서 CSV의 `rate` 열은 타깃 혼입을 막기 위해 거절한다. 예측은 `(n,)` 또는 `(n, 1)` 형상만 허용하고 NaN/Inf 및 변환 overflow를 확인한다.
- 시간은 명시적인 날짜 문자열을 사용한다. 숫자를 Unix epoch로 추측하거나 timezone이 있는 시간을 조용히 제거하지 않는다. 데이터는 동일한 현지 시간의 timezone 없는 타임스탬프로 정리한다.
- canonical 센서 preset은 열 이름으로 매칭한다. 다른 헤더를 38열 위치로 해석할 때만 `--allow-positional-schema`를 명시한다. 기본값은 열 이름을 엄격하게 확인한다.
- float 센서 선택은 기본값이다. 정수 센서도 포함하려면 `--feature-policy numeric`; 일부 피처/순서를 지정하려면 `--feature-columns name1,name2`를 사용한다. 학습 구간의 schema를 저장하고 추론 때 필요한 열이 없으면 오류를 낸다.

### temporal 모드의 날짜와 관측 가용성

각 입력 날짜는 자정부터 일정 간격으로 채워진 완전한 하루여야 하며 case 내 날짜가 연속이어야 한다. 기본값은 `samples_per_day=1440`, `sample_period_minutes=1`이다. 더 성긴 데이터라면 **두 설정의 곱이 1440**이 되도록 지정한다. 예를 들어 하루 32관측이면 `--samples-per-day 32 --sample-period-minutes 45`다. 잘못된 시간 간격, 불완전한 날, 중간 날짜 공백을 자동 보간하거나 행수만 맞추지 않는다.

센서의 관측일 `D`는 타깃 날짜 `D + forecast_horizon_days`에 이름으로 연결한다. 기본 horizon은 1일이다. 이는 **D일 관측이 모두 끝난 뒤 다음 타깃을 예측**한다는 계약이다. 타깃이 가리키는 값의 실제 공개 지연은 원본에 없으므로 별도 지연이 있으면 `--gap-days`를 보수적으로 설정한다. 학습 타깃이 검증 예측 시점보다 앞서는지도 확인한다.

과거 context만 제공하는 입력 날짜는 타깃 행 없이 포함할 수 있다. 따라서 test 입력에 직전 관측 이력을 붙이고 템플릿에는 예측할 날짜만 둘 수 있다. 시작 부분에 이력이 부족하면 최초 관측일을 반복하며 미래 관측을 가져오지 않는다. 다만 입력 중간의 날짜 공백은 허용하지 않는다.

원본의 알려진 데이터 보정은 설정으로 유지했다. `baseline`은 `CASE_43` 앞 787행을 제거한다. `dl`, `sliding`, `y_log`, `sliding_weather`, `flow_stacking`은 `CASE_43`의 `2022-03-21`, `TEST_04`의 `2022-01-27`~`2022-01-29`를 제외한다. 이 규칙은 전처리보다 먼저 적용한다. 다른 데이터에서는 JSON의 `excluded_dates`, `row_offsets`를 비우거나 바꾼다. 날짜 제외 후에도 temporal의 완전한 날짜 계약을 만족해야 한다.

## 5. 학습·추론 예시

아래 경로는 예시다. 데이터와 모델 가중치는 ZIP에 포함되지 않는다. 출력 경로는 새 폴더 또는 빈 폴더를 사용한다. 모든 회귀 명령의 기본 protocol은 `temporal`이다.

### 5일 sliding TextCNN2D

```bash
python train.py --experiment sliding \
  --train-input-dir ./open/train_input \
  --train-target-dir ./open/train_target \
  --output-dir ./runs/sliding_v2 \
  --temporal-folds 3 --epochs 100 --batch-size 32

python inference.py \
  --artifact-dir ./runs/sliding_v2 \
  --test-input-dir ./open/test_input \
  --template-dir ./open/test_target \
  --output-dir ./submission/sliding_v2 \
  --batch-size 32
```

검증은 초기 학습 구간 뒤의 날짜 블록을 순차적으로 평가한다. 기본 `purge_overlap=true`는 학습과 검증 window의 관측 기간 중복을 제거한다. `--gap-days N`은 시간 간격을 추가한다. 데이터가 너무 짧아 fold가 비면 fold 수를 몰래 줄이지 않고 오류를 낸다. 더 긴 데이터 또는 더 작은 `--temporal-folds`를 사용한다. `--no-purge-overlap`은 과거 이력의 겹침을 의도적으로 허용하는 별도 선택이며 기본 평가보다 느슨하다.

DL은 설정한 고정 epoch만 학습하고 outer 검증 데이터를 `fit()`에 전달하지 않는다. `--patience`, 학습용 `--folds`, `--validation-cases`는 legacy 인자이며 temporal CLI에서 명시하면 오류다. 평가 후 기본적으로 전체 학습 데이터로 deployment 모델을 다시 fit한다. 이 추가 학습을 생략하려면 `--no-refit-full`을 사용한다. 이 경우 기본 추론은 가장 마지막 temporal fold를 사용한다.

추론의 `--folds 0,1`은 저장된 두 fold의 **역변환된 rate**를 평균한다. 생략하면 deployment 모델 하나를 사용하므로 전체 fold 평균과 다르다. 추론 시점이 선택 모델의 마지막 학습 타깃 시점보다 뒤인지 검사한다. 과거 case나 시점이 겹치는 기존 대회 테스트를 의도적으로 예측하려면 `--allow-historical-inference`를 추가한다. 이 출력은 미래 예측 성능 검증으로 해석할 수 없다.

### TextCNN1D / BiLSTM / baseline

```bash
python train.py --experiment dl \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/dl_v2 --temporal-folds 3

python train.py --experiment y_log \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/y_log_v2 --temporal-folds 3

python train.py --experiment baseline \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/baseline_v2 --temporal-folds 3
```

### Nested temporal stacking

```bash
# 두 후보로 실행 확인; outer 학습 내부에서도 시간 순으로 분할
python train.py --experiment tutorial \
  --models ridge,decision_tree --best-n 2 \
  --temporal-folds 3 --inner-folds 3 \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/tutorial_v2

# 28종 후보 전체: requirements-full.txt 필요, 실행 비용이 큼
python train.py --experiment flow_stacking \
  --temporal-folds 3 --inner-folds 3 \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/flow_v2
```

inner OOF의 초기 warmup에는 예측이 없으므로 메타 모델 학습에서 제외한다. 후보·모델 개수 선택은 outer 학습 내부에서 끝내고 outer 검증은 원래의 clipping하지 않은 `rate`로 평가한다. nested 분할에 충분한 날짜가 없으면 오류다. 두 실험의 추론 CLI는 위 sliding 예시에서 artifact 경로만 바꾸면 된다.

### 기상 특성

```bash
python train.py --experiment sliding_weather \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --weather-csv ./pp_Gangneung_weather.csv --weather-lag-days 0 \
  --output-dir ./runs/weather_v2 --temporal-folds 3

python inference.py \
  --artifact-dir ./runs/weather_v2 \
  --test-input-dir ./open/test_input --template-dir ./open/test_target \
  --weather-csv ./pp_Gangneung_weather.csv \
  --output-dir ./submission/weather_v2
```

기본 외부 CSV는 CP949, 날짜 열은 `일시`다. `temporal`의 lag 0은 관측일 D의 일별 날씨를 D일이 끝난 뒤 사용한다. 공개가 하루 늦으면 `--weather-lag-days 1`로 D-1 관측을 사용한다. 미래 타깃 날짜의 **실제 관측 날씨**를 연결하지 않는다. 날씨의 공개 시점은 파일에 없으므로 운영자가 lag를 맞춰야 한다. 중복/누락 날짜·피처 충돌은 오류다. 기상 피처 수는 동적으로 정하며 61에 고정하지 않는다.

### 원본 비교 실험과 유사 case 검색

```bash
# 원본의 forward window·callback·검증 정책 비교
python train.py --config ./configs/sliding_notebook_boundaries.json \
  --protocol legacy \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/sliding_legacy

# 회귀가 아닌 유사 case 검색 (기본 protocol=legacy)
python train.py --experiment neighbors \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/neighbors

python inference.py --artifact-dir ./runs/neighbors \
  --test-input-dir ./open/test_input --template-dir ./open/test_target \
  --output-dir ./neighbors_result
```

legacy는 과거 노트북의 정보 사용 조건을 재현하기 위한 모드다. `scaling_scope=fold`만 지정해도 피처 선정·IQR·결측 처리·미래 window까지 독립적인 시간 평가로 바뀌지는 않는다. `neighbors.csv`는 query case·순위·이웃 ID·내적 점수이며 생육률 제출 파일이 아니다.

## 6. 설정 확인과 오류 처리

JSON preset 다음에 CLI 인자가 적용된다. 미지의 JSON key, 잘못된 수치/boolean, 중복 모델 이름, 모순된 실험 선택은 오류다. CLI는 필요한 입력 경로를 항상 요구한다.

```bash
python train.py --config ./configs/sliding.json \
  --train-input-dir ./open/train_input --train-target-dir ./open/train_target \
  --output-dir ./runs/check --print-config

python train.py --help
python inference.py --help
```

원본 데이터 예외를 해제하는 JSON 예시:

```json
{
  "experiment": "sliding",
  "protocol": "temporal",
  "excluded_dates": {},
  "row_offsets": {},
  "temporal_folds": 3,
  "forecast_horizon_days": 1,
  "seed": 1011,
  "epochs": 100
}
```

## 7. 메모리·재현성·저장

과거 sliding은 `(sample, window)` 인덱스를 저장하고 필요한 batch만 실제 텐서로 만든다. TensorFlow generator와 prefetch 1을 사용하고 fold 종료/실패 시 세션을 정리한다. Standard/MinMax는 incremental 통계를 사용하고 추론 CSV는 case별로 처리한다. 여러 deep fold를 선택하면 case마다 모델을 다시 읽는 I/O 비용이 있으므로 기본 deployment 모델 추론이 더 단순하다.

`--max-tensor-mb 1024`는 float32 일별 텐서와 2개 window batch의 예상 크기를 검사한다. 추론의 `--batch-size` override도 이 검사에 반영한다. **프로세스 전체 RAM 상한은 아니다.** 학습 시 일별 DataFrame은 보유하며 exact quantile/RobustScaler, 모델 가중치·optimizer·활성값 등은 별도 메모리를 사용한다. 큰 데이터에서는 batch/피처 수를 줄이고 실제 RAM/GPU 메모리를 측정해야 한다.

기본 seed는 1011이다. Python/NumPy/지원 회귀기/TensorFlow seed를 설정하며 temporal은 deterministic TensorFlow 연산 요청이 기본이다. 해시 seed는 프로세스 시작 전 `PYTHONHASHSEED=1011`로 설정한다. 버전·장치·병렬 BLAS가 바뀌면 비트 단위 재현까지 보장하지 않는다.

학습 artifact에는 다음을 저장한다.

- `manifest.json`: protocol/version, resolved 설정, 실제 피처, fold 역할·학습 시간 범위, deployment ID, 입력·실행 코드 SHA-256, 패키지/런타임/seed 관련 환경, 모든 산출물 크기·체크섬.
- `config.json`, `metrics.json`, `validation_predictions.csv`: 설정, 실제 검증 행의 원래 rate 단위 RMSE, 평가된 행과 warmup 행 수.
- temporal DL: fold별 전처리·타깃 변환·`.weights.h5`·학습 history. deployment에도 별도 파일을 만든다.
- temporal stacking: fold별 ensemble과 내부 선택 진단. 최종 재학습 모델에는 별도 검증 점수를 부여하지 않는다.
- legacy: 원래의 전처리/타깃/가중치 또는 모델 파일과 강화된 공통 manifest.

임시 폴더에 저장한 뒤 성공하면 최종 폴더를 게시한다. 입력 파일이나 실행 코드가 학습 도중 바뀌면 게시를 거절한다. 실패 시 임시 산출물을 정리하며 기존 비어 있지 않은 결과는 덮어쓰지 않는다. 제출 CSV도 전체 검증 후 한 번에 게시한다. 프로세스 강제 종료로 lock/staging이 남으면 실제 실행 중인 작업이 없는지 확인한 후 해당 찌꺼기를 정리해야 한다. 자동 stale lock 삭제나 중단 학습 resume는 구현하지 않았다.

추론은 모델 역직렬화 전에 선언된 모든 파일의 크기·SHA-256과 경로를 확인한다. 체크섬은 손상/혼합 실행 탐지용이며 임의의 pickle을 안전하게 만드는 인증 장치가 아니다. 본인이 만든 신뢰할 수 있는 `.joblib`만 사용한다. v1 artifact를 v2로 임의 해석하지 않으며 새 코드로 재학습해야 한다. v1 코드와 기존 결과는 별도로 보관할 수 있다.

## 8. 검증과 해석 범위

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_temporal*.py' -v
```

최종 검증은 **150개 테스트, 실패·오류·skip 0개**다. 실제 TensorFlow의 네 모델 연산, DL/슬라이딩 CLI 왕복, 시간 순 DL 및 nested stacking, 저장 손상·원자적 롤백과 시간 누수 방지 조건을 포함한다. TensorFlow가 없으면 관련 5개 실행 테스트만 skip한다. 구체적인 환경과 결과는 [VALIDATION.md](VALIDATION.md)를 따른다.

원본 대회 데이터·기상 원본·기존 체크포인트가 제공되지 않아 실제 점수, 대회 전체 데이터의 런타임/RAM, 과거 제출값과의 동등성은 검증하지 않았다. 시간 순 평가는 향후 날짜에 대한 평가이며 미관측 농장/case 일반화 시험은 별도로 설계해야 한다. v2의 검증 정책 변경으로 점수와 예측값이 v1 또는 legacy와 달라질 수 있다.
