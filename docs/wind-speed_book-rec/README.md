# DACON wind-speed · book-rec — 리뷰 반영 v2

사용자가 제공한 코드 추출본과 이전 모듈화 버전을 검토하여, Python 실행 코드·테스트·README를 개선한 배포본입니다. 두 프로젝트는 각각 독립적으로 실행할 수 있습니다.

| 프로젝트 | 실제 구현 범위 | 실행 파일 |
| --- | --- | --- |
| `wind-speed/` | 원본 8개 피처와 3개 기본 모델을 사용하는 stacking, 개선된 검증·저장·추론, 원본 기초 분석 | `train.py`, `inference.py`, `analyze.py` |
| `book-rec/` | 원본 train/test 병합·통계·Parquet 저장의 오류 처리·메모리·재현성 개선 | `analyze.py` |

## 이전 버전과 달라진 핵심

- 풍속의 기본 `--protocol safe`는 **fold별 학습 행에서만 인코더·스케일러를 fit**합니다.
- 모델 선택에는 development OOF 점수만 사용합니다. outer holdout의 정답은 모델 선택에 사용하지 않고 실제 선택 조합의 평가에만 사용합니다.
- 실제 전체 timestamp 열이 있을 때 `--split time`으로 동일 시각 그룹을 유지한 순방향 검증을 할 수 있습니다. timestamp가 없을 때의 기본값은 `random`이며 시간 순 검증이라고 주장하지 않습니다.
- 원본 계산을 비교하려면 `--protocol notebook`을 사용합니다. 이 모드는 원문의 스케일링 위치·마지막 fold 모델 선택·`robust`의 MinMax 매핑도 유지합니다.
- `safe`의 `--scaler robust`는 실제 `RobustScaler`입니다. 미관측 시간대는 해당 fold에서 `-1`로 인코딩합니다.
- 풍속 ID는 문자열로 읽어 앞자리 0을 보존합니다. 도서는 원문 dtype 추론을 기본으로 유지하며 `--id-dtype string`을 선택할 수 있습니다.
- 기존 출력은 기본적으로 보호합니다. 결과를 교체할 때만 `--overwrite`를 사용하세요.

상세 리뷰는 `REVIEW.md`, 실행한 검증과 한계는 `VALIDATION.md`, 전체 옵션과 입력 규칙은 폴더별 `README.md`에 있습니다.

## 원본 노트북·추출본 보존

첨부물은 `.ipynb` JSON이 아닌 **코드 추출 `.txt`**입니다. 원본 `wind-speed/Final.ipynb`·`book-rec/EDA.ipynb`를 재생성하거나 대체하지 않았습니다. ZIP에는 두 원본 노트북 자체가 포함되어 있지 않습니다.

기존 노트북은 그대로 두고, 이 ZIP의 두 폴더 안에 있는 Python 파일과 문서를 같은 위치에 추가·갱신하세요. 기존 폴더 전체를 삭제한 뒤 교체하지 마세요. `requirements.txt`, `reference/`의 추출본과 `SOURCE_MANIFEST.json`은 이전 배포본과 동일합니다.

- `wind-speed/reference/dacon_wind_speed_actual_code.txt`
- `book-rec/reference/dacon_book_rec_actual_code.txt`

참조 파일의 Colab 셀은 원문 보존을 위해 유지했고, 실행용 `.py`에서는 제거했습니다.

## 설치

아래 명령은 이 README가 있는 디렉터리에서 실행합니다. Python 3.10 이상을 사용하며 실제 검증 환경은 `VALIDATION.md`에 적었습니다.

```bash
python -m pip install -r wind-speed/requirements.txt -r book-rec/requirements.txt
```

## 풍속: timestamp가 없는 원본 CSV

무작위 검증을 명시적으로 사용합니다. 전처리 통계의 fold 유입과 holdout을 이용한 자동 모델 선택을 제거하지만, **시간 의존 데이터의 미래 일반화 성능을 검증한 결과는 아닙니다.**

```bash
python wind-speed/train.py \
  --train-csv data/wind/train.csv \
  --test-csv data/wind/test.csv \
  --sample-submission-csv data/wind/sample_submission.csv \
  --model-path outputs_v2/wind_random.joblib \
  --metrics-path outputs_v2/wind_random.metrics.json \
  --output-csv outputs_v2/wind_random_submission.csv \
  --protocol safe --split random \
  --cv 10 --best-n 3 --scaler standard --seed 42 --n-jobs 1
```

## 풍속: 실제 전체 timestamp가 있는 CSV

아래 예시는 **train/test 양쪽에 실제 `timestamp` 열이 있을 때만** 실행할 수 있습니다. 원본 추출본의 월·일·시간대 또는 ID에서 연도나 기록 순서를 임의 추정해 이 열을 만들면 안 됩니다.

```bash
python wind-speed/train.py \
  --train-csv data/wind/train_with_timestamp.csv \
  --test-csv data/wind/test_with_timestamp.csv \
  --sample-submission-csv data/wind/sample_submission.csv \
  --model-path outputs_v2/wind_time.joblib \
  --metrics-path outputs_v2/wind_time.metrics.json \
  --output-csv outputs_v2/wind_time_submission.csv \
  --protocol safe --split time --time-column timestamp \
  --gap-groups 1 --holdout-fraction 0.25 \
  --cv 5 --best-n 3 --scaler standard --seed 42 --n-jobs 1 \
  --predict-batch-size 4096
```

`timestamp`는 `2024-01-01T00:00:00+09:00`처럼 전체 날짜를 포함한 ISO 시각입니다. UTC로 정규화하며 timezone이 없는 값은 UTC로 해석합니다. 한 파일에서 timezone 유무를 혼합하지 않습니다. 같은 시각의 행은 하나의 그룹입니다. `--gap-groups 1`은 고유 시각 그룹 1개이며 **1행·1시간·1일을 뜻하지 않습니다.**

time 모드의 `holdout_fraction`은 고유 timestamp 그룹 수에 적용하므로 실제 행 비율과 다를 수 있습니다. OOF 예측이 없는 초기 행은 메타 학습에서 제외합니다. 테스트 시각은 전체 학습 데이터의 마지막 시각보다 뒤여야 합니다. 테스트 행을 정렬하지 않으므로 제출 순서는 유지합니다. gap은 검증 버퍼이며 피처 가용성·정답 지연·예측 horizon을 자동 보장하지 않습니다.

## 풍속: 저장 모델 독립 추론

```bash
python wind-speed/inference.py \
  --model-path outputs_v2/wind_time.joblib \
  --test-csv data/wind/test_with_timestamp.csv \
  --sample-submission-csv data/wind/sample_submission.csv \
  --output-csv outputs_v2/wind_time_submission_reloaded.csv \
  --predict-batch-size 4096
```

random 모드 모델은 timestamp가 필요하지 않습니다. v2 모델은 v2의 `src/wind_speed/`와 함께 사용하세요. v1 모델 파일은 이 버전에서 다시 학습해야 합니다. 버전 불일치와 명시적 우회 옵션은 폴더 README에 설명합니다.

원본 계산 비교 실행은 다음과 같습니다. 이 모드의 점수는 개선된 검증 결과와 같은 조건이 아닙니다.

```bash
python wind-speed/train.py \
  --train-csv data/wind/train.csv \
  --model-path outputs_v2/wind_notebook.joblib \
  --protocol notebook --split random --cv 10 --best-n 3 \
  --scaler standard --seed 42 --n-jobs 1
```

## 도서: 병합·분석

```bash
python book-rec/analyze.py \
  --train-csv data/book/train.csv \
  --test-csv data/book/test.csv \
  --output-parquet outputs_v2/book_total.parquet \
  --report-json outputs_v2/book_eda_report.json \
  --id-dtype string --hash-inputs
```

원문 dtype 추론을 재현하려면 `--id-dtype string`을 생략하거나 `--id-dtype infer`를 사용하세요. 두 모드 모두 pandas 기본 결측치 인식을 유지합니다. `--hash-inputs`는 SHA-256 기록을 위해 CSV를 한 번 더 읽습니다.

도서 원문에는 모델·평가·추론·명시적 시간축이 없습니다. 이를 새로 만들지 않았습니다. `data_src='test'`의 `Book-Rating=-9`는 관측 정답이 아닙니다. 합본을 그대로 학습 테이블이라고 해석하면 안 됩니다.

## 테스트

```bash
python -m unittest discover -s wind-speed/tests -v
python -m unittest discover -s book-rec/tests -v
```

실제 대회 CSV가 없어 점수 상승이나 실데이터의 처리 시간·최대 메모리를 측정하지 않았습니다. 이번 검증은 데이터 분리·저장·입력 예외·원문 호환 모드의 정확성을 합성 데이터에서 확인한 결과입니다.
