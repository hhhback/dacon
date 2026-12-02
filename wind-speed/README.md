# wind-speed — 검토·개선 버전 v2

`Final.ipynb` 추출본의 **8개 피처, Bagging·ExtraTrees·RandomForest, OOF stacking, LinearRegression, log→exp/소수 2자리**는 유지했습니다. 기본 `safe` 프로토콜은 fold 내부 전처리, 개발 데이터만으로 모델 선택, 선택한 조합의 holdout 평가를 적용합니다. 원본 수치 비교에는 명시적으로 `--protocol notebook`을 사용합니다.

## 원본과 파일 범위

첨부물은 `.ipynb` JSON이 아닌 셀 코드 추출본입니다. `Final.ipynb`를 재생성하거나 수정하지 않았습니다. 기존 저장소의 노트북은 그대로 두고 이 폴더의 `.py`·README를 추가/교체하세요. `reference/dacon_wind_speed_actual_code.txt`와 `requirements.txt`는 이전 버전에서 변경하지 않았습니다. `.py`에는 Colab 마운트, Colab 경로, 노트북 magic이 없습니다.

## 검토에서 수정한 핵심 사항

| 항목 | 이전 동작 | v2 기본 `safe` |
| --- | --- | --- |
| 전처리 누수 | 전체 학습의 LabelEncoder, 내부 CV 이전 scaler fit | 각 fold의 학습 행에서만 encoder·scaler fit |
| 미관측 시간대 | LabelEncoder가 오류 발생 | fold별 OrdinalEncoder, 미관측 범주 `-1` |
| `robust` 분기 | 이름과 달리 MinMaxScaler | 실제 RobustScaler |
| 모델 선택 | 마지막 fold 모델의 holdout MAE | **개발 데이터의 유효 OOF MAE**로 선택; outer holdout 타깃 미사용 |
| 검증 점수 | `best_n<3`이어도 3개 전체 조합 점수 | 실제 선택된 조합의 holdout MAE |
| 시간 분할 | 무작위 분할만 존재 | 명시한 전체 timestamp 기준 순방향 분할, 동일 시각 그룹과 gap 유지 |
| 시간 OOF | 초기 행 처리 없음 | 과거 학습 이력이 없는 warmup 행은 NaN 유지 후 메타 학습에서 제외 |
| 추론 메모리 | `테스트 행 수 × fold 수` 행렬 | fold 예측을 누적 평균하고 선택적 배치 변환·추론 |
| 재현성 | seed 위주 | seed, 기본 단일 worker, 버전·설정·데이터 지문·분할 감사정보 저장 |
| 입출력 | 잘못된 헤더/덮어쓰기 위험 | 원시 CSV 헤더 검사, ID 검증, 경로·hardlink·부모자식 충돌 검사, 원자적 파일 쓰기 |

`safe`는 원본 결과와 수치가 달라질 수 있습니다. 검증 방식을 바꾼 개선 버전이므로 성능 향상을 보장하지 않습니다.

## 파일 구성

| 파일 | 역할 |
| --- | --- |
| `train.py` / `inference.py` / `analyze.py` | 학습 / 저장 모델 추론 / 원본 기초 분석 CLI |
| `src/wind_speed/config.py` | 입력 피처, 프로토콜, 분할·실행 설정 검사 |
| `src/wind_speed/preprocessing.py` | 타깃 검사·로그 변환, fold별 encoder/scaler |
| `src/wind_speed/splits.py` | timestamp 파싱, 그룹 보존 분할, OOF 마스크, 미래 추론 검사 |
| `src/wind_speed/models.py` | base models, fold 학습, fold별 전처리·예측 상태 |
| `src/wind_speed/pipeline.py` | 개발 OOF 선택 → holdout 평가 → 최종 재학습 |
| `src/wind_speed/legacy.py` | 명시적으로 선택하는 원본 notebook 호환 동작 |
| `src/wind_speed/artifacts.py` | v2 모델 스키마 검증, 배치 추론, 저장·로드 |
| `src/wind_speed/io.py` | CSV 검증, 경로 충돌 방지, 원자적·덮어쓰기 보호 출력 |
| `src/wind_speed/analysis.py`, `cli.py` | 분석 파일 저장, argparse 진입점 |
| `tests/` | 누수·시간 순서·선택 조합·재현성·원본 호환·오류 회귀 테스트 |

전처리는 모델과 함께 필요한 학습 상태입니다. 독립 CSV 전처리 export, 새로운 모델, 튜닝 단계, 외부 데이터 수집은 만들지 않았습니다.

## 설치

Python 3.10 이상을 사용합니다. 아래는 `wind-speed` 폴더에서 실행하는 예시입니다.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell 활성화는 `.venv\Scripts\Activate.ps1`입니다. 여러 줄 명령은 사용하는 쉘의 줄 연결 문법에 맞춰 실행하거나 한 줄로 붙이면 됩니다. CLI는 자기 위치의 `src`를 가져옵니다. 데이터·출력의 상대 경로는 호출한 쉘의 현재 위치 기준이며 `~`도 확장합니다.

## 입력 데이터

학습 CSV는 `ID`, `풍속 (m/s)`와 아래 **정확히 8개 학습 피처**가 필요합니다. 테스트 CSV는 `ID`와 같은 피처가 필요합니다.

| 순서 | 피처명 |
| --- | --- |
| 1 | `월` |
| 2 | `일` |
| 3 | `측정 시간대` |
| 4 | `이슬점 온도(°C)` |
| 5 | `대기압(mbar)` |
| 6 | `증기압 부족량(mbar)` |
| 7 | `공기 밀도 (g/m**3)` |
| 8 | `풍향 (deg)` |

열 이름의 공백·단위를 보존하세요. ID는 문자열로 읽어 `001` 같은 선행 0을 보존합니다. 파일 내 ID 누락·중복을 거부합니다. 원시 CSV의 중복/빈 헤더와 헤더보다 필드가 많은 행도 거부하여 pandas가 열을 자동 변경하거나 잘못된 행 인덱스를 추론하는 문제를 막습니다.

타깃은 유한한 양수여야 합니다. 결측치, 0, 음수는 `log1p`나 임의 수치로 보정하지 않습니다. 선택 피처의 결측치·무한대·숫자로 바꿀 수 없는 수치 피처는 오류입니다. `safe`에서 새 측정 시간대는 각 fold encoder의 `-1`로 인코딩합니다. 결측 시간대를 미관측 범주와 혼동하지 않고 거부합니다.

sample submission은 `ID`, `풍속 (m/s)`를 포함하고 테스트의 행 수·ID·순서와 같아야 합니다. 타깃 열만 채우고 입력 순서·나머지 열을 유지합니다. 대회 데이터는 ZIP에 포함하지 않았습니다.

## 실행 예시

### 1. 기본 실행: random split을 명시적으로 사용

제공된 코드 추출본에서는 연도가 포함된 측정 timestamp 열을 확인할 수 없습니다. 따라서 기본값을 임의 시간 분할로 가장하지 않고 `random`으로 둡니다.

```bash
python train.py \
  --train-csv data/train.csv \
  --test-csv data/test.csv \
  --sample-submission-csv data/sample_submission.csv \
  --model-path artifacts/wind_safe.joblib \
  --metrics-path artifacts/wind_safe.metrics.json \
  --output-csv outputs/submission_safe.csv \
  --protocol safe --split random \
  --best-n 3 --scaler standard --cv 10 --seed 42 --n-jobs 1 \
  --predict-batch-size 10000
```

`safe` 기본값은 `best_n=3`, `scaler=standard`, `cv=10`, `seed=42`, `holdout_fraction=0.25`, `n_jobs=1`입니다. 모델 내부 병렬화를 원하면 `--n-jobs -1`을 명시할 수 있습니다. fold·모델 루프는 병렬화하지 않아 중첩 병렬화를 피합니다.

모델만 학습하려면 `--test-csv`, `--sample-submission-csv`, `--output-csv` 세 인자를 함께 생략합니다. `--metrics-path`를 생략하면 모델 경로의 확장자를 `.metrics.json`으로 바꿔 사용합니다. 입력 경로를 출력으로 지정하거나 출력끼리 같은 파일/부모자식 경로를 지정하면 학습 전에 중단합니다.

### 2. 실제 전체 timestamp가 있을 때만 time split

CSV에 신뢰할 수 있는 별도의 `observed_at` 열이 실제로 있다고 가정한 예시입니다. `월`, `일`, `ID`, 현재 행 순서에서 연도나 순서를 만들어 넣지 않습니다.

```bash
python train.py \
  --train-csv data/train_with_timestamp.csv \
  --model-path artifacts/wind_time.joblib \
  --metrics-path artifacts/wind_time.metrics.json \
  --protocol safe --split time --time-column observed_at \
  --cv 5 --holdout-fraction 0.25 --gap-groups 2 \
  --best-n 3 --scaler robust --seed 42 --n-jobs 1 \
  --predict-batch-size 10000
```

시간 분할의 동작은 다음과 같습니다.

1. `YYYY-MM-DD` 또는 `YYYY-MM-DDTHH:MM:SS` 형태의 전체 ISO 날짜/시각을 요구합니다. 숫자 epoch, 연도 없는 월/일, 결측·잘못된 날짜는 거부합니다. 이미 datetime dtype인 Python API 입력도 지원합니다.
2. timezone offset은 UTC로 정규화합니다. timezone 없는 ISO 값은 **UTC로 해석**합니다. 한 입력 파일에서 timezone 있는 값과 없는 값을 섞으면 오류입니다. 시간대 없는 한국 현지 시각은 필요 시 호출 전에 명시적 `+09:00`으로 정리하세요.
3. 학습 행을 timestamp로 안정 정렬합니다. 동일 시각에 여러 행이 있으면 하나의 그룹으로 취급하고 학습/검증 양쪽으로 나누지 않습니다. timestamp 열은 **분할용 메타데이터**이며 8개 모델 피처에 추가하지 않습니다.
4. outer holdout은 마지막 `ceil(고유 timestamp 수 × holdout_fraction)`개 그룹입니다. 그 직전 `gap_groups`개 그룹을 개발 데이터에서 제외합니다.
5. 내부 CV는 과거 학습 구간을 확장하고 그 뒤 구간을 검증하는 방식입니다. 같은 수의 고유 timestamp 그룹을 검증 블록으로 사용하고, 각 fold 학습 끝과 검증 시작 사이에도 지정 gap을 둡니다. 시간 모드에서는 shuffle을 사용하지 않습니다.
6. 최초 warmup 행은 과거 이력이 부족해 OOF 예측을 만들 수 없습니다. 해당 OOF는 NaN으로 두고 **모델 선택 점수·메타 회귀 학습에서 제외**합니다. 0으로 채우지 않습니다.

`--gap-groups 2`는 서로 다른 관측 timestamp **2개 그룹**입니다. 2행이나 2시간을 뜻하지 않습니다. 관측 간격이 불규칙하면 검증 블록의 실제 시간 길이도 다릅니다. 이 gap은 CV 완충 구간이며 예측 horizon·정답 수집 지연을 자동 보장하지 않습니다.

분할 후 필요한 고유 timestamp 그룹이나 학습 행이 부족하면 명확한 오류를 내고 중단합니다. `cv`, gap을 줄이거나 실제 과거 데이터를 늘려야 합니다. 원본의 날씨 피처가 예측 시점에 관측 가능하다는 가정은 유지됩니다. timestamp 분할만으로 피처의 실제 가용 시점이나 미래 정보 유입 여부까지 증명하지는 않습니다.

### 3. 저장 모델로 추론

```bash
python inference.py \
  --model-path artifacts/wind_safe.joblib \
  --test-csv data/test.csv \
  --sample-submission-csv data/sample_submission.csv \
  --output-csv outputs/submission.csv \
  --predict-batch-size 10000
```

time 모델은 테스트에도 **같은 timestamp 열**이 필요하고 모든 테스트 시각이 전체 학습 데이터의 마지막 timestamp보다 엄격히 뒤여야 합니다. 학습 cutoff와 같거나 과거인 테스트는 거부합니다. 미래 테스트 행은 정렬되지 않아도 되며 출력은 테스트 입력 순서를 그대로 유지합니다. 과거 구간 평가는 학습 CLI의 forward holdout/CV를 사용하세요.

### 4. 기존 출력 덮어쓰기

기존 출력 파일은 기본적으로 보호합니다. 재실행하여 같은 파일을 바꾸려면 해당 명령에 `--overwrite`를 추가합니다. 모델·JSON·CSV·분석 그림은 각각 임시 파일에 완성한 뒤 원자적으로 공개합니다. 파일 쓰기 실패 시 그 파일의 기존 내용을 보존합니다. 여러 산출물 전체를 하나의 파일시스템 트랜잭션으로 묶지는 않으므로 저장 장치 오류 시 앞서 성공한 파일만 남을 수 있습니다.

### 5. 원본 notebook 호환 모드

```bash
python train.py \
  --train-csv data/train.csv \
  --test-csv data/test.csv \
  --sample-submission-csv data/sample_submission.csv \
  --model-path artifacts/wind_notebook.joblib \
  --output-csv outputs/submission_notebook.csv \
  --protocol notebook --best-n 3 --scaler standard --cv 10 --seed 42 --n-jobs 1
```

notebook 모드는 원본 비교용입니다. `random`, 25% holdout만 지원하고 전체 학습 LabelEncoder, 내부 CV 전 scaler fit, 마지막 fold 모델에 의한 holdout 선택을 유지합니다. `robust`도 원본처럼 MinMaxScaler가 되며 경고를 표시합니다. `best_n<3`의 원본 `validation_all_models_mae`는 여전히 3개 전체 모델 조합의 점수입니다. CLI에서 n_jobs를 생략하면 이 모드만 원본대로 `-1`을 사용합니다.

안전한 검증을 위한 기본 모드는 `safe`입니다. notebook 모드는 누수나 선택 편향을 해결한 결과로 해석하면 안 됩니다. 버전·부동소수점 합산 환경이 다르면 원래 대회 환경과 비트 단위 결과가 같다고 보장할 수 없습니다.

### 6. 원본 분석

```bash
python analyze.py --train-csv data/train.csv --output-dir outputs/analysis
```

원본에 있던 `train.info()`, `train.head()`, 타깃/로그 타깃 분포를 `train_info.txt`, `train_head.csv`, `target_histograms.png`로 저장합니다. 필요하면 `--font-family`로 설치된 폰트를 고를 수 있습니다.

## 검증 점수와 모델 저장

Safe 학습 순서는 **outer 분할 → 개발 데이터 내부 OOF → 개발 OOF MAE로 base 선택 → 선택된 OOF 열로 meta fit → 선택 조합을 outer holdout에서 평가 → 전체 학습 데이터로 최종 OOF 학습**입니다. 모델 선택에서 outer holdout 타깃을 사용하지 않습니다. 같은 holdout 점수를 보며 반복해서 옵션을 바꾸면 그 holdout에도 과적합할 수 있습니다.

metrics에는 다음을 기록합니다.

- `base_development_oof_mae`: 모델 선택에 실제 사용한 개발 OOF 점수.
- `base_holdout_mae_diagnostic_only`: 참고용 base holdout 점수; 선택에 사용하지 않음.
- `selected_model_names`, `validation_model_names`, `validation_selected_models_mae`: 실제 선택된 조합과 그 조합의 holdout 결과.
- `development_meta_rows`, `final_meta_rows`, `*_warmup_excluded_rows`: OOF 사용·제외 행 수.
- `split_audit`, `holdout_split_audit`, `development_fold_audit`, `final_fold_audit`: timestamp 범위, 그룹 수, gap, fold별 행 수.
- 원본 피처 순서, 모델 파라미터, config, Python/NumPy/pandas/scikit-learn/joblib 버전과 학습 내용 지문.

모든 최종 fold의 **자기 encoder·scaler·모델**과 메타 회귀를 저장합니다. 추론 시 다시 fit하지 않습니다. 현재 파일 형식은 `wind-speed-stacking-v2`입니다. v1 joblib은 조용히 변환하지 않고 재학습 안내와 함께 거부합니다. 스키마·모델/encoder/scaler 타입·입력 차원·fitted state·fold 수·시간 cutoff를 확인합니다.

저장된 런타임 버전이 현재와 다르면 기본적으로 로드를 거부합니다. 동일 버전을 설치하는 것이 우선입니다. 차이를 감수하는 경우에만 `--allow-version-mismatch`로 명시적으로 허용할 수 있습니다. 이는 호환성이나 같은 수치를 보장하는 옵션이 아닙니다. joblib은 신뢰하는 파일만 로드하세요.

## 성능·메모리·재현성의 범위

세 base 모델의 sklearn 기본 트리 설정은 유지했습니다. fold 평균은 누적 합으로 계산하므로 `테스트 행 수 × fold 수` 임시 행렬을 만들지 않습니다. holdout용 fold 모델은 평균/OOF를 얻은 뒤 보관하지 않습니다. 최종 선택 fold 모델은 추론에 필요하므로 모두 저장하며 모델 파일 크기는 fold 수에 비례해 증가합니다.

`--predict-batch-size`는 수치 피처 변환과 모델 예측용 중간 메모리를 제한합니다. CSV 자체는 pandas로 전체를 읽으며 결과 벡터·학습 OOF·최종 fold 모델도 메모리에 남습니다. 전체 작업이 streaming CSV 처리가 되는 것은 아닙니다.

Python/NumPy와 각 estimator·splitter의 seed를 고정합니다. Safe 기본값은 `n_jobs=1`입니다. Python 프로세스 hash seed가 필요한 환경에서는 실행 전에 설정해야 합니다. 같은 입력·같은 라이브러리 버전·단일 worker 환경의 재실행은 테스트하지만 다른 라이브러리/플랫폼/병렬 설정까지 비트 단위 동일성을 보장하지 않습니다.

## 테스트와 검증 한계

```bash
python -m unittest discover -s tests -v
```

주요 테스트는 fold별 fit 통계, holdout 타깃 변조 시 모델 선택 불변, 선택 조합 점수 재계산, safe RobustScaler, 재학습·저장/로드·배치 추론 일치, timestamp tie/forward/gap, warmup NaN/제외, 미래 cutoff·입력 순서, 잘못된 timestamp·config·CSV, 파일 충돌·원자적 실패 보존, 손상 artifact·스키마 차원, 원본 notebook 수치 비교를 다룹니다.

첨부에는 실제 대회 데이터와 원래 실행 환경이 없습니다. 따라서 검증은 합성 데이터와 원본 알고리즘 비교로 수행했으며 실제 대회 MAE, 메모리 최고점, 원래 제출 결과 재현은 측정하지 않았습니다. 새로운 학습법이나 데이터 수집 단계는 추가하지 않았고, 원본 노트북도 변경하지 않았습니다.
