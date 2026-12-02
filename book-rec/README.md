# book-rec v2: 검증과 재현성을 보강한 전처리·EDA CLI

첨부한 `dacon_book_rec_actual_code.txt`의 `EDA.ipynb` 코드 셀을 모듈과 CLI로 분리했습니다. 실제 구현 범위는 **train/test 병합, 기초 통계, Parquet 저장**입니다.

## v2 리뷰에서 고친 부분

| 발견한 문제 | 개선 내용 |
| --- | --- |
| pandas가 CSV 중복 헤더를 자동으로 바꿔 원본 오류를 숨길 수 있음 | 원시 헤더를 먼저 읽어 중복·빈 열 이름을 오류로 처리합니다. |
| 헤더보다 많은 필드를 가진 행에서 pandas가 암묵적으로 인덱스를 만들거나 값을 버릴 수 있음 | `index_col=False`와 파서 경고의 오류 처리를 함께 사용합니다. |
| 숫자로 보이는 ID가 선행 0을 잃거나 train/test에서 서로 다른 타입으로 추론될 수 있음 | 기본 추론은 유지하고 명시적 `--id-dtype string` 옵션을 추가합니다. |
| 정규화한 경로 문자열만 비교하면 기존 hard link를 놓침 | 파일 identity를 비교하고 input/output alias, 출력 symlink, 출력 간 부모 경로 충돌을 거부합니다. |
| 결과 확인 후 다른 프로세스가 같은 이름을 만들면 기존 파일을 덮어쓸 수 있음 | `--overwrite`가 없으면 atomic no-replace 파일 생성을 사용합니다. |
| 병합 뒤에도 train·test·total 세 프레임을 모두 보관하고 전체 결측 boolean 행렬을 만듦 | total과 shape metadata만 보관하고 결측 개수는 열 단위로 계산합니다. |
| 출력만으로 실행 옵션·추론 dtype·라이브러리 버전·입력 파일을 추적하기 어려움 | 재현성 metadata와 선택적 SHA-256을 JSON에 기록합니다. |

정상 입력에서 원문 계산은 유지합니다. 의도적으로 바뀐 기본 동작은 잘못된 CSV/경로에 명시적으로 실패하는 것입니다. ID 문자열화는 옵션을 지정한 경우에만 적용합니다.

## 원본 보존과 구현 범위

- 이 폴더는 기존 `hhhback/dacon/book-rec/`에 추가하는 파일입니다. 기존 `EDA.ipynb`는 그대로 두면 됩니다.
- 제공된 입력은 코드 추출 `.txt`이며 원본 `.ipynb` 파일은 아닙니다. 이 배포본은 같은 이름의 노트북을 새로 만들거나 덮어쓰지 않습니다. 출력·메타데이터·마크다운 셀을 복원했다고 주장하지 않습니다.
- 원문 추출본은 `reference/dacon_book_rec_actual_code.txt`에 그대로 보관합니다. 통합 배포본의 `SOURCE_MANIFEST.json`에서 SHA-256을 확인할 수 있습니다.
- 노트북에는 추천 모델 정의, 학습, 검증, 추론, 제출 파일 생성이 없습니다. 따라서 `train.py`, `inference.py`를 만들지 않았습니다. 원문의 PyTorch·scikit-learn import만으로 학습 단계가 있다고 간주하지 않았습니다.
- Drive 마운트, 작업 디렉터리 매직, 인라인 그래프 매직과 사용되지 않는 import는 실행 코드에서 제거했습니다.

## 폴더 구조

```text
book-rec/
├── analyze.py
├── README.md
├── requirements.txt
├── src/
│   └── book_rec/
│       ├── __init__.py
│       ├── preprocess.py
│       ├── analysis.py
│       └── io.py
├── tests/
│   ├── test_workflow.py
│   ├── test_io.py
│   └── test_cli.py
└── reference/
    └── dacon_book_rec_actual_code.txt
```

기존 저장소에 있던 `EDA.ipynb`, 데이터, 다른 파일은 이 목록 밖에서 그대로 유지합니다.

## 환경 준비

Python 3.10 이상을 사용합니다. 의존성은 NumPy, pandas, PyArrow입니다. PyArrow는 Parquet 입출력에 사용하며 GPU·PyTorch는 필요하지 않습니다.

```bash
cd book-rec
python -m pip install -r requirements.txt
```

`requirements.txt`는 지원 범위를 지정합니다. 특정 버전의 완전한 잠금 파일은 아닙니다.

## 실행

```bash
python analyze.py \
  --train-csv ./open/train.csv \
  --test-csv ./open/test.csv \
  --output-parquet ./outputs/total.parquet \
  --report-json ./outputs/eda_report.json
```

경로는 모두 인자로 받습니다. 위 `open/`·`outputs/`는 예시입니다. 현재 디렉터리를 변경하지 않으므로, 다른 디렉터리에서 스크립트의 절대 경로와 원하는 데이터 경로를 지정해도 실행할 수 있습니다. 출력 파일의 상위 디렉터리는 자동으로 만듭니다.

기존 결과를 다시 만들려면 `--overwrite`를 추가합니다. 입력 CSV와 같은 경로로 저장하는 것은 이 옵션으로도 허용하지 않습니다. 입력이 UTF-8이 아니면 `--encoding cp949`처럼 지정합니다.

ID의 선행 0을 보존하고 입력 파일 해시까지 기록하려면 다음과 같이 실행합니다.

```bash
python analyze.py \
  --train-csv ./open/train.csv \
  --test-csv ./open/test.csv \
  --output-parquet ./outputs/total.parquet \
  --report-json ./outputs/eda_report.json \
  --id-dtype string \
  --hash-inputs \
  --overwrite
```

`--id-dtype string`은 `User-ID`, `Book-ID`에 pandas 문자열 dtype을 지정합니다. `001`과 `1`을 구별하지만 `NA` 같은 문자열의 기본 결측치 인식은 바꾸지 않습니다. `Age`를 비롯한 다른 열은 원래 방식으로 추론합니다. 기본값 `--id-dtype infer`에서는 원문처럼 pandas가 타입을 결정하므로 선행 0이 제거될 수 있습니다. 기본값으로 train의 정수 ID와 test의 문자열 ID가 혼합되어 Parquet 직렬화가 불가능하면, 데이터를 몰래 변환하지 않고 `--id-dtype string` 검토를 안내하며 실패합니다.

```bash
python analyze.py --help
```

## 입력 규칙과 보존한 동작

| 항목 | 동작 |
| --- | --- |
| CSV 로딩 | `pd.read_csv`의 기본 dtype 추론·결측치 인식을 유지합니다. ID를 별도로 문자열 변환하지 않습니다. |
| 필수 train 열 | `Book-Rating`, `User-ID`, `Book-ID`, `Location`, `Age`와 실제 입력에 있는 나머지 열을 모두 유지합니다. |
| 필수 test 열 | `Book-Rating`, `data_src`를 제외한 **모든 train 열**이 필요합니다. 빠진 열은 이름을 명시해 실패합니다. |
| `data_src` | train에는 `train`, test에는 `test`를 할당합니다. 입력에 같은 이름의 열이 이미 있으면 원문처럼 덮어씁니다. |
| test `Book-Rating` | 항상 `-9`를 할당합니다. test에 기존 평점이 있어도 원문처럼 덮어씁니다. 이 값은 예측값이 아니라 출처 구분용 자리표시자입니다. |
| 열 정렬 | `test[train.columns]`로 train 열 순서에 맞춥니다. test에만 있는 추가 열은 병합 결과에서 제외하고 보고서와 stderr에 표시합니다. |
| 행 정렬 | train 행 다음에 test 행을 붙입니다. 정렬·중복 제거·인덱스 초기화를 하지 않습니다. |
| Parquet 인덱스 | `to_parquet(index=None)`으로 원문의 기본 동작을 유지합니다. 두 CSV에서 생긴 중복 인덱스도 저장합니다. |
| 결측치·나이 | 값을 채우거나 이상치를 제거하지 않습니다. |
| 고유값 개수 | `nunique()`의 기본값으로 결측치를 제외합니다. |

헤더만 있고 데이터 행이 없는 CSV는 허용합니다. train 또는 test가 0행이어도 스키마가 맞으면 병합하며, 둘 다 0행이면 0행 Parquet와 빈 데이터 통계를 만듭니다. 파일 자체가 비었거나 공백뿐인 경우, 헤더가 중복되거나 비어 있는 경우, 따옴표가 닫히지 않은 경우, 헤더보다 많은 필드를 가진 행은 오류로 처리합니다. 헤더보다 필드가 적은 행은 원문의 pandas 동작에 따라 부족한 값을 결측치로 읽습니다. 헤더 이름을 trim하거나 임의로 고치지 않습니다.

**시간 분할과 데이터 누수:** 이 소스에는 모델 학습, 검증 분할, 날짜 해석 로직이 없습니다. 따라서 시간 순서 분할을 새로 만들지 않았습니다. 합본 통계는 탐색적 분석이며 일반화 성능 평가가 아닙니다. 이후 모델을 추가한다면 `data_src='train'`의 실제 정답만 사용하고, 검증 방식과 시점 기준은 실제 데이터 정의에 맞춰 별도로 정해야 합니다. 합본의 `-9`를 정답으로 학습하거나 합본 통계로 검증용 전처리를 fit하는 코드는 포함되어 있지 않습니다.

## 출력과 노트북 대응

| 원본 셀 | 모듈/결과 | 보존한 계산 |
| --- | --- | --- |
| Cell 2 | `preprocess.prepare_data()` → `total.parquet` | 출처 열, test 평점 `-9`, train 스키마 기준 병합 |
| Cell 3 | JSON `columns` | 전체 열 이름·순서 |
| Cell 4 | JSON `null_counts` | `total.isnull().sum()` |
| Cell 5 | JSON `train_shape`, `test_shape` | 출처 열·평점 열을 할당한 **뒤의** train/test shape |
| Cell 6 | JSON `unique_counts` | `User-ID`, `Book-ID` 고유값 개수 |
| Cell 7 | `io.write_outputs()` | Parquet 저장 |
| Cell 8 | JSON `unique_counts.Location` | `Location` 고유값 개수 |
| Cell 9 | JSON `age_describe` | `total['Age'].describe().round(2)` |

보고서는 UTF-8 JSON으로 저장하고 stdout에도 출력합니다. 추가로 `total_shape`, `dtypes`, 제외한 test 전용 열, 입력 파일 정보, 실행 옵션, Python/NumPy/pandas/PyArrow 버전을 기록합니다. `Age`가 숫자로 추론되면 count/mean/std/min/분위수/max가 나옵니다. 문자열로 추론되면 pandas의 원래 `describe()`에 따라 count/unique/top/freq가 나옵니다. 숫자로 강제 변환하지 않습니다. 전부 결측치인 열의 통계처럼 `NaN`이 생기면 유효한 JSON의 `null`로만 표현을 바꿉니다.

무한대 통계가 생기면 JSON에서는 문자열 `"Infinity"` 또는 `"-Infinity"`로 나타냅니다. Parquet의 원래 값은 그대로 둡니다.

### 출력 안전성과 실패 처리

- train과 test가 같은 실제 파일을 가리키면 실패합니다. `~`, 상대 경로, symlink 경로, 기존 hard link를 통해 input과 output이 같은 파일이 되는 경우도 차단합니다.
- 출력은 일반 파일이어야 합니다. 출력 symlink는 깨진 symlink를 포함해 거부합니다. 출력 부모가 파일인 경우나 Parquet 목적지를 JSON 목적지의 부모 디렉터리로 지정한 경우도 거부합니다.
- Parquet와 JSON을 둘 다 임시 파일에 직렬화한 후 커밋합니다. 직렬화 단계가 실패하면 기존 결과 파일을 유지하고 임시 파일을 정리합니다. 이 과정에서 만든 빈 디렉터리는 남을 수 있습니다.
- `--overwrite`가 없으면 같은 디렉터리에서 hard link 기반 atomic no-replace 생성을 사용합니다. 다른 프로세스가 결과 파일을 먼저 만들어도 덮어쓰지 않습니다. 해당 파일시스템이 hard link를 지원하지 않으면 오류로 종료하므로 일반 로컬 디스크에서 실행합니다. `--overwrite`는 기존 일반 파일의 원자적 교체를 허용합니다.
- **두 결과 파일의 커밋은 하나의 트랜잭션이 아닙니다.** 첫 번째 Parquet를 저장한 뒤 JSON 저장에 실패하면 `Partial output commit` 오류에 이미 저장한 경로를 표시합니다. 이때 보고서는 없거나 이전 실행의 파일일 수 있습니다. 원인을 해결한 후 같은 명령에 `--overwrite`를 붙여 두 결과를 함께 다시 생성합니다.
- 임시 파일 정리 자체에 실패하면 그 사실도 명시합니다. 입력/스키마/저장 오류의 CLI 종료 코드는 2입니다.

### 재현성과 메모리

이 작업은 난수를 사용하지 않아 seed 옵션이 필요하지 않습니다. 동일한 입력·옵션·라이브러리 버전에서 논리적인 표와 통계를 비교할 수 있습니다. CSV dtype 추론, `describe()`와 Parquet 메타데이터는 버전에 영향을 받을 수 있으므로, 보고서의 버전 정보를 함께 보관합니다. Parquet 바이트 수준 동일성을 보장하는 설정은 아닙니다.

`input_files`에는 절대 경로, 크기, 수정 시각, 파일 identity를 기록합니다. `--hash-inputs`를 지정하면 각 CSV를 1 MiB 버퍼로 한 번 더 읽어 SHA-256을 기록합니다. 기본값은 추가 전체 읽기를 하지 않습니다. 해시 계산·CSV 읽기 도중의 일반적인 파일 변경을 stat 정보로 확인하지만 파일 잠금을 잡지는 않습니다. 실행 중에는 입력 파일을 수정하지 않아야 합니다.

v2는 임시 marked 프레임의 feature 배열을 깊은 복사하지 않고, 병합 후에는 total과 원문 shape metadata만 반환합니다. 원본 DataFrame을 함수 내부에서 변경하지 않습니다. `null_counts`는 전체 boolean 행렬 대신 한 열씩 계산합니다. 입력 두 CSV와 병합 결과를 동시에 만드는 순간의 메모리는 여전히 필요하며, 고유값 집계와 문자열 데이터도 메모리를 사용합니다. **이 구현은 in-memory 분석이며 대용량 스트리밍 분석이 아닙니다.** 메모리가 부족하면 명확한 오류를 내지만 자동 샘플링이나 값 삭제를 하지 않습니다. 실제 데이터 전체에서 메모리 감소율이나 처리속도를 측정한 수치는 없습니다.

API를 직접 사용하는 경우 `PreparedData`는 v1의 `train`·`test` 전체 프레임 대신 `train_shape`·`test_shape`를 제공합니다. 실제 병합 데이터는 동일하게 `total`에 있습니다.

## 검증

```bash
python -m unittest discover -s tests -v
```

28개 테스트는 합성 데이터로 다음을 검증합니다.

- 원문 병합과의 값·열·인덱스 일치, 기존 출처 열 덮어쓰기, 입력 불변성, 누락 열·중복 열, 빈 데이터
- 기본 dtype 추론과 ID 문자열 옵션, 숫자·문자·전부 결측·무한대 Age 통계, 엄격한 JSON 표현
- 원시 CSV 중복/빈 헤더, 초과 필드, 깨진 따옴표, 짧은 행, 인코딩·경로 오류
- `~`·상대 경로·hard link·symlink 입력 보호, 기존 출력, 잘못된 출력 디렉터리
- JSON/Parquet 직렬화 실패 시 기존 결과 보존·임시 파일 정리, 두 번째 커밋 실패, 다른 프로세스의 출력 생성 경쟁
- 실제 PyArrow 저장·재로딩, 다른 작업 디렉터리에서 CLI 전체 실행, 입력 해시·버전·옵션 기록

PyArrow 미설치 시 Parquet/CLI 관련 테스트는 skip됩니다. 전체 검증을 하려면 의존성을 먼저 설치해야 합니다. 별도 pytest 설치는 필요하지 않습니다.

원본 대회 CSV는 첨부되지 않았습니다. 실제 데이터 전체 통계나 기존 `total.parquet`와의 대조를 수행한 결과는 포함하지 않습니다.
