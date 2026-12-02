# TC v2 — 검증 누수를 줄인 학습·평가·추론 파이프라인

`hhhback/dacon/TC`의 `Feature_Engineering.ipynb`와 `baseline.ipynb`에서 추출한 실제 코드를 리팩토링한 개선 버전입니다. **원본 피처 수식과 모델 구성을 유지하면서, 기본 실행에서는 피처 선택·스케일러·타깃 기반 필터를 각 fold의 학습 데이터 안에서만 적용합니다.** 전체 스태킹의 독립 평가용 `evaluate.py`, 입력 검증, 재현성 설정, 모델 묶음 저장, 회귀 테스트를 추가했습니다.

v1 및 원본과 동일한 학습 범위를 재생하려면 `--cv-mode legacy`를 명시하세요. v2 기본값은 `--cv-mode fold-local --n-jobs 1`입니다. 학습 범위와 재현성 설정이 달라졌으므로 기본 모드의 예측이 과거 제출값과 같다고 주장하지 않습니다. 실제 대회 CSV가 제공되지 않아 대회 점수나 성능 향상도 확인하지 않았습니다.

## 1. 리뷰 결과와 반영 내용

| 발견한 문제 | 중요도 | v2의 수정 | 검증 방식 |
| --- | --- | --- | --- |
| 전체 학습 타깃으로 피처 선택 후 KFold 수행 | 높음 | fold 학습 행으로만 LightGBM 선택 | selector가 받은 행·타깃 추적, 검증 타깃 변경 시 해당 fold 결과 불변 확인 |
| 전체 데이터로 스케일러 fit 후 KFold 수행 | 높음 | 선택 전·후 스케일러 모두 fold 학습 행에만 fit | 검증 행이 fit에 포함되지 않는지 확인 |
| baseline이 전체 최고 타깃 행을 CV 전에 삭제 | 높음 | fold 학습 부분의 최댓값만 제거; 검증 행은 모두 유지 | 최고 타깃을 포함한 OOF 전체 행 커버리지·필터 범위 검증 |
| 메타 모델을 포함한 전체 스태킹의 독립 평가 경로 부재 | 높음 | 외부 fold마다 전체 학습을 반복하는 `evaluate.py` | 외부 검증 행이 전처리·기본 모델·메타 모델 학습에 참여하지 않는지 검증 |
| 관련 소재·개체의 여러 행이 있으면 행 단위 랜덤 분할로 정보 공유 가능 | 데이터 조건에 따라 높음 | `--group-column`으로 내부·외부 GroupKFold | 학습·검증 group 집합의 분리 확인 |
| 유효한 ID `NA`, `NULL`, `nan`이 결측값으로 바뀜 | 중간 | ID·group에만 문자열 converter | 리터럴 ID, 앞자리 0, 템플릿 순서 보존 검증 |
| 혼합 ID 타입, 잘못된 CSV, 복소수·무한값 | 중간 | 명시적 오류; 임의 보간·형변환·행 삭제 방지 | malformed CSV와 경계 입력 테스트 |
| 정수 곱셈·덧셈 overflow가 작은 수로 조용히 순환 | 중간 | Python 정수로 범위 확인 후 원본 연산 | signed/unsigned overflow 거부, 정상 dtype·값 보존 |
| 실패한 재학습 후 이전 fitted 상태 잔존 가능 | 중간 | 실패한 fit/refit의 학습 상태 무효화 | 실패 이후 transform/predict 거부 확인 |
| 부가 파일 저장 실패 시 불완전한 모델 묶음 노출 | 중간 | 임시 폴더에서 전체 저장 후 게시, manifest 검증 | 부분 저장 방지, 누락·변조·메타데이터 불일치 탐지 |
| CPU 전체 사용 기본값, gain 동률 순서, 환경 기록 부족 | 중간 | worker 1, 결정적 LightGBM 설정, 안정 정렬, 환경 기록 | legacy 결과 보존과 새 설정 적용 확인 |
| 사용자 지정 ID·타깃·그룹 이름과 진단 출력 열이 충돌 | 중간 | 비어 있는 출력 열 이름을 할당하고 보고서에 실제 이름 기록 | `prediction`, `outer_fold`, `oof_bagging` 역할 이름 회귀 테스트 |
| NMAE 분모 0 또는 극단적 수치 합산 overflow | 중간 | 정의되지 않은 NMAE는 null, 안전한 계산 또는 명확한 오류 | 영 타깃, 복소수, float64 경계값·작은 잔차 검증 |
| 추론 모델에 OOF·학습 진단 배열 중복 저장 | 낮음 | 진단 CSV 분리, 추론 객체에서 불필요한 배열 제외 | 저장 전후 예측 일치와 학습 객체 불변 확인 |

원본의 Atomic Interaction 수식과 `robust` 분기는 변경하면 예측 의미가 달라집니다. 오류 가능성을 문서에 표시하고 실제 실행식을 보존했습니다.

## 2. 원본 보존과 기존 프로젝트 적용

첨부물은 `.ipynb` 자체가 아닌 `dacon_TC_actual_code.txt` 코드 추출본입니다. 원본 노트북·대회 데이터·과거 학습 모델은 첨부되지 않았습니다.

- `source_reference/dacon_TC_actual_code.txt`는 제공받은 원문 그대로입니다. 고정 경로·노트북 문법이 남아 있는 참조 자료이며 실행 모듈이 아닙니다.
- `source_reference/SOURCE_MANIFEST.json`에 원문 파일의 식별 정보를 기록합니다.
- ZIP은 기존 `.ipynb`를 삭제하거나 덮어쓰지 않습니다. 원본인 것처럼 노트북을 재구성하지도 않았습니다.
- 기존 `hhhback/dacon/TC/`에 ZIP의 `TC/` 내용을 **합쳐서** 적용하세요. 기존 폴더 전체를 삭제한 뒤 교체하지 마세요. 동명 Python 파일·README는 차이를 확인하고 교체하세요.
- v2 모델 형식은 `artifact_version=2`입니다. **v1의 `model.joblib`은 v2에서 로드하지 않습니다.** v2로 재학습하거나 해당 모델을 만든 v1 코드를 사용하세요.

## 3. 파일 구성

| 경로 | 역할 |
| --- | --- |
| `train.py` | 최종 추론용 모델 학습·저장 |
| `evaluate.py` | 전체 파이프라인의 외부 검증 예측·지표 생성 |
| `inference.py` | 모델 묶음 검증·로드, 제출 CSV 생성 |
| `src/config.py`, `src/cli.py` | 공통 설정과 CLI 옵션 |
| `src/data.py` | CSV, ID, group, 타깃 및 제출 형식 검증 |
| `src/features.py` | 원본 피처 수식·순서 보존 |
| `src/selection.py` | 반복 표본 LightGBM gain 선택 |
| `src/fold_model.py` | fold별 전처리·기본 모델과 OOF 스태킹 |
| `src/models.py` | 원본 기본 모델 설정과 legacy 스태킹 |
| `src/pipeline.py` | fold-local / legacy 연결 |
| `src/evaluation.py` | 외부 KFold/GroupKFold 평가 |
| `src/artifacts.py` | 완전한 묶음 저장, manifest·메타데이터·모델 구조 검증 |
| `src/metrics.py`, `src/utils.py` | 지표, seed, 로그, 환경 정보, SHA-256 |
| `tests/` | 원본 회귀 비교, 누수 경계, 입력·저장·CLI 테스트 |
| `VALIDATION.md` | 최종 테스트 결과와 검증 범위 |
| `requirements.txt` | 검증 환경의 직접 의존성 버전 |
| `source_reference/` | 변경하지 않은 코드 추출본과 식별 정보 |

## 4. 보존한 원본 알고리즘

| 항목 | `feature-engineering` | `baseline` |
| --- | --- | --- |
| 원본 | `Feature_Engineering.ipynb` | `baseline.ipynb` |
| 모델·분할 기본 seed | `42` | `811` |
| 피처 생성 | 아래 6종 지표 | `number_of_elements * mean_atomic_mass` |
| 피처 선택 | 1,000회, 반복별 무작위 20열, 평균 gain 상위 100열 | 없음 |
| 표본 추출 seed | `42`부터 매회 1 증가 | 사용하지 않음 |
| 기본 스케일러 | `StandardScaler` | 동일 |
| Bagging | `n_estimators=20` | `n_estimators=20` |
| ExtraTrees | `n_estimators=200` | `n_estimators=500` |
| RandomForest | `n_estimators=200` | `n_estimators=200` |
| 내부 CV 수 | `10` | `10` |
| 메타 모델 | `LinearRegression()` | 동일 |
| 추론 | 각 기본 모델의 fold 예측 평균 → 메타 모델 | 동일 |

기본 모델 순서는 `bagging`, `extra_trees`, `random_forest`입니다. 저장된 fold 모델을 사용하며 마지막에 전체 데이터로 기본 모델을 다시 fit하지 않습니다. 예측값의 반올림·클리핑도 하지 않습니다.

### 실제 피처 수식

`ε = 1e-9`입니다. 아래 `mean_*`은 대표 예시이며, 실제로는 해당 문자열을 포함하는 통계량별 열을 수집합니다.

| 지표 | 실제 실행식의 예 |
| --- | --- |
| Electron Mobility | `mean_ElectronAffinity / (mean_atomic_radius + ε)` |
| Electron Interaction | `mean_Valence / (mean_fie + ε)` |
| Phonon Density | `mean_atomic_mass / (mean_Density + ε)` |
| Structural Stability | `mean_atomic_mass / (mean_atomic_radius + ε)` |
| Thermal Behavior | `mean_FusionHeat / (mean_ThermalConductivity + ε)` |
| Atomic Interaction | `(entropy_atomic_mass + entropy_atomic_mass) / (entropy_fie + ε)` |

Atomic Interaction 주석은 `mass + radius`를 설명하지만 **실제 셀은 `mass + mass`**입니다. 실행식을 유지했으며 radius 열은 짝 구성에만 사용됩니다. 원본 문자열 치환으로 생긴 `entropy_fie_Atomic_Interaction_Index`, `wentropy_fie_Atomic_Interaction_Index`라는 이름도 유지합니다.

피처 연결은 **열 순서에 따른 substring 검색과 위치 기반 `zip`**입니다. 접두어를 추론해 다른 방식으로 연결하지 않습니다. 그룹별 열 수가 다르면 짧은 쪽까지만 계산하고 경고 및 보고서에 기록합니다. 추론 입력은 저장된 학습 열 순서로 정렬합니다.

`--scaler robust`도 원본 실행 분기를 따라 **`MinMaxScaler`**를 사용합니다. 이름과 다른 동작이지만 `RobustScaler`로 자동 교체하지 않았습니다.

LightGBM은 해당 피처가 추출된 반복들의 gain 평균으로 순위를 계산합니다. 추출되지 않은 반복을 0점으로 넣지 않습니다. 선택 전에 생성 피처 전체를 스케일링하고, 선택 후 **스케일링 전 피처 값**으로 돌아가 선택 열의 최종 스케일러를 fit합니다. v2는 이 절차를 각 fold의 학습 부분 안에서 수행합니다.

`--seed`와 `--selection-seed`는 독립적입니다. 모델 seed를 바꿔도 표본 추출 seed는 지정하지 않는 한 42입니다.

## 5. 학습·평가 모드의 의미

### 기본 `fold-local`

1. 내부 fold의 학습·검증 행을 분리합니다. group을 지정했다면 동일 group이 양쪽에 나뉘지 않습니다.
2. baseline 필터가 켜져 있으면 **해당 학습 부분**의 타깃 최댓값과 같은 모든 행을 학습에서 제외합니다. 검증 행은 제외하지 않습니다.
3. 남은 학습 행으로 피처 변환·선택·스케일러와 세 기본 모델을 학습합니다.
4. 저장한 전처리를 검증 행에 적용하여 OOF 예측 3개 열을 채웁니다.
5. 모든 행에 OOF 예측이 한 번씩 채워지면 선형 메타 모델을 학습합니다.

fold마다 선택 피처와 스케일러가 달라도 각자의 상태를 저장하므로 추론할 수 있습니다. 보고서의 피처 합집합은 참고용이며 모든 모델이 공유하는 입력 열이 아닙니다.

baseline의 최고 타깃 제거는 원본 처리 규칙입니다. **최고 타깃이 잘못된 관측값이라는 근거는 코드만으로 확인할 수 없습니다.** `--keep-max-target`으로 필터를 끄고 비교할 수 있습니다. 모든 타깃이 같아 필터가 학습 행 전체를 지우면 명확히 실패하며 이 옵션을 안내합니다.

### OOF 진단과 전체 모델 평가

`oof_predictions.csv`는 메타 모델을 **학습하기 위한 데이터**입니다. 기본 모델 OOF NMAE는 진단용입니다. 이 OOF 행에 학습한 메타 모델을 다시 적용한 점수를 독립 성능처럼 보고하지 않습니다.

`evaluate.py`는 외부 fold마다 전체 파이프라인을 다시 학습합니다. 외부 검증 행은 피처 선택·스케일링·타깃 필터·기본 모델·메타 모델 학습에서 제외하며, 최고 타깃 행도 평가에 포함합니다. 모든 외부 예측을 합쳐 MAE와 NMAE를 계산합니다. fold별 NMAE의 단순 평균을 전체 NMAE로 대체하지 않습니다.

이 평가에서 내부 CV는 스태킹 학습용입니다. **자동 하이퍼파라미터 탐색은 수행하지 않습니다.** 같은 외부 점수를 보며 설정을 반복 선택하면 평가에도 선택 편향이 생길 수 있습니다. 최종 비교용 holdout을 유지하거나 탐색까지 포함한 평가 설계를 추가하세요.

### 그룹·시간 분할

기본은 seed를 고정한 shuffled KFold입니다. 동일 소재·조성·개체의 여러 행이 있다면 신뢰할 수 있는 열을 `--group-column composition_group`처럼 지정하세요. 내부·외부 분할 모두 GroupKFold를 사용하며 해당 열은 모델 입력에서 제외합니다.

그룹 열을 자동으로 만들지는 않습니다. 예시의 `composition_group`은 실제 데이터에 마련한 올바른 그룹 열을 뜻합니다. 각 외부 학습 부분에도 내부 CV를 구성할 만큼의 그룹이 있어야 하며 부족하면 오류를 냅니다.

원본에는 검증 가능한 시간 열과 시간순 예측 조건이 없습니다. 임의 날짜 열을 만들거나 시계열 분할을 적용하지 않았습니다. 실제 목표가 미래 시점 예측이라면 시간 기준 분할, 그룹 중복, 예측 시점의 피처 사용 가능성을 별도로 설계해야 합니다.

### 원본 비교용 `legacy`

`--cv-mode legacy`는 전역 선택·스케일링, baseline의 전체 최고 타깃 행 삭제, 원본 gain 정렬과 LightGBM 인자를 유지합니다. 원본 회귀 비교에 사용하세요. `evaluate.py`는 legacy를 거부하며 group CV도 legacy에서 지원하지 않습니다.

## 6. 설치와 데이터

검증 환경은 **Python 3.12.16**입니다. Python 3.12 가상환경에서 설치하세요.

```text
cd TC
python -m pip install -r requirements.txt
```

패키지 버전은 이번 검증 환경의 버전입니다. 원본의 역사적 환경을 복원한 lock 파일이 아니며 원본에는 당시 버전이 없습니다. 전이 의존성 전체를 고정한 파일도 아니므로 실제 배포 시 학습 환경 전체를 보관하세요.

| CSV | 필요한 내용 |
| --- | --- |
| 학습·평가 | `ID`, `critical_temp`, 원본 수치 피처; 그룹 옵션 사용 시 group 열 |
| 추론 | `ID`, 학습 때 사용한 원본 수치 피처; 타깃 제외 |
| 제출 템플릿(선택) | `ID`, `critical_temp`; 추론 CSV와 정확히 같은 ID 집합 |

그룹으로 학습한 모델도 추론에서는 group 열이 필수가 아닙니다. 해당 열이 있으면 식별자로 검증한 뒤 모델 피처에서 제외합니다.

CSV의 ID·group은 문자열로 읽어 `0001`, `NA`, `NULL`, `nan`을 보존합니다. 빈 문자열·공백만 있는 식별자는 거부합니다. DataFrame API에서는 동질적인 문자열 또는 정수 ID를 사용하세요. `1`과 `"1"`을 임의로 같은 ID로 바꾸지 않습니다.

수치 피처·타깃의 NaN·무한값·복소수·float64 범위, 중복·누락·추가 열을 검사합니다. 결측값을 임의로 대체하거나 열을 조용히 삭제하지 않습니다. 실제 데이터와 과거 모델은 ZIP에 포함되어 있지 않습니다.

baseline과 저장된 모델 추론에서는 LightGBM을 실행하지 않습니다. baseline 전용 환경은 NumPy·pandas·scikit-learn·joblib으로 실행할 수 있고 전체 requirements 설치는 두 모드의 학습을 지원합니다. 최종 스태킹에 사용하지 않은 GPU XGBoost·CatBoost·KNN 선언, EDA 그래프, 중복 import, 전역 warning 숨김, 노트북 magic, 고정 로컬·Colab 경로는 실행 모듈에서 제외했습니다.

## 7. 실행 예시

명령은 한 줄이므로 Bash와 PowerShell에서 별도 줄 연결 문법 없이 사용할 수 있습니다. `TC/`에서 실행하고 경로에 공백이 있으면 따옴표로 감싸세요. 출력은 새 폴더·파일 경로를 사용합니다.

### 작은 설정으로 실행 확인

```text
python train.py --variant feature-engineering --train-csv data/train.csv --output-dir artifacts/fe_dev --cv-mode fold-local --cv 2 --selection-iterations 5 --selection-sample-size 20 --selection-top-k 30 --n-jobs 1
python inference.py --model-dir artifacts/fe_dev --test-csv data/test.csv --sample-submission data/sample_submission.csv --output submission/fe_dev.csv --batch-size 2048
```

이 예시는 실행 확인용이며 원본 기본 반복 수·피처 수·fold 수와 다른 결과입니다.

### Feature Engineering 기본 학습

```text
python train.py --variant feature-engineering --train-csv data/train.csv --output-dir artifacts/fe_v2 --cv-mode fold-local --cv 10 --selection-iterations 1000 --n-jobs 1
```

### baseline 학습

```text
python train.py --variant baseline --train-csv data/train.csv --output-dir artifacts/baseline_v2 --cv-mode fold-local --n-jobs 1
python train.py --variant baseline --train-csv data/train.csv --output-dir artifacts/baseline_keep_max --keep-max-target --n-jobs 1
```

첫 명령은 학습 fold 내부의 최고 타깃 필터를 유지하고 두 번째는 필터를 끕니다.

### 외부 검증: 작은 설정부터 확인

```text
python evaluate.py --variant feature-engineering --train-csv data/train.csv --output-dir evaluation/fe_dev --outer-cv 3 --cv 2 --selection-iterations 5 --selection-top-k 30 --n-jobs 1
python evaluate.py --variant baseline --train-csv data/train.csv --output-dir evaluation/baseline_v2 --outer-cv 5 --cv 5 --n-jobs 1
```

FE의 외부 5-fold·내부 5-fold 평가입니다. 선택 반복 수는 fold별로 적용됩니다.

```text
python evaluate.py --variant feature-engineering --train-csv data/train.csv --output-dir evaluation/fe_v2 --outer-cv 5 --cv 5 --selection-iterations 1000 --n-jobs 1
```

평가는 검증 결과를 저장하며 최종 제출용 모델을 만들지 않습니다. 설정 결정 후 `train.py`를 별도로 실행하세요.

### 관련 소재 행을 group으로 분리

다음 CSV에는 실제 `composition_group` 열이 있어야 합니다.

```text
python train.py --variant baseline --train-csv data/train_with_groups.csv --group-column composition_group --output-dir artifacts/baseline_grouped --cv 5 --n-jobs 1
python evaluate.py --variant baseline --train-csv data/train_with_groups.csv --group-column composition_group --output-dir evaluation/baseline_grouped --outer-cv 5 --cv 5 --n-jobs 1
```

### 원본 동작 비교용 legacy

```text
python train.py --variant feature-engineering --cv-mode legacy --train-csv data/train.csv --output-dir artifacts/fe_legacy --seed 42 --cv 10 --selection-iterations 1000 --selection-sample-size 20 --selection-top-k 100 --selection-seed 42 --n-jobs -1
python train.py --variant baseline --cv-mode legacy --train-csv data/train.csv --output-dir artifacts/baseline_legacy --seed 811 --cv 10 --n-jobs -1
```

동일 라이브러리 환경에서 원본 로직을 비교하는 설정입니다. 과거 환경과의 비트 단위 동일성을 보장하지 않습니다.

### 제출 템플릿 없는 배치 추론

```text
python inference.py --model-dir artifacts/baseline_v2 --test-csv data/test.csv --output submission/baseline_v2.csv --batch-size 2048
```

템플릿이 없으면 추론 CSV 순서대로 `ID`, `critical_temp`를 출력합니다. 템플릿이 있으면 ID로 매칭해 템플릿 행·열 순서를 보존하며 다른 열도 유지합니다.

## 8. 주요 옵션

학습과 평가의 공통 옵션입니다.

| 옵션 | 기본값 | 의미 |
| --- | --- | --- |
| `--train-csv`, `--output-dir` | 필수 | 입력과 새롭거나 비어 있는 출력 폴더 |
| `--variant` | `feature-engineering` | FE / baseline |
| `--cv-mode` | `fold-local` | fold별 전처리; legacy는 원본 재생용 |
| `--cv` | `10` | 스태킹 학습용 내부 fold 수 |
| `--seed` | FE `42`, baseline `811` | 모델·분할 seed |
| `--n-jobs` | `1` | worker 수; `-1`은 가용 CPU 활용 |
| `--scaler` | `standard` | standard / minmax / robust; robust도 원본 호환 MinMax |
| `--selection-iterations` | `1000` | FE의 fold당 LightGBM 선택 학습 횟수 |
| `--selection-sample-size` | `20` | 반복별 비복원 추출 열 수 |
| `--selection-top-k` | `100` | 관측 피처 중 선택 열 수 상한 |
| `--selection-seed` | `42` | 첫 표본 추출 seed |
| `--keep-max-target` | 꺼짐 | baseline 최고 타깃 필터 비활성화 |
| `--group-column` | 없음 | 그룹 분할용 열; 모델에서 제외 |
| `--id-column`, `--target-column` | ID, critical_temp | 식별자·타깃 이름 |
| `--encoding` | utf-8 | CSV 인코딩 |

평가 전용 `--outer-cv`는 기본 `5`입니다. 선택 옵션은 baseline에서 사용하지 않으며 FE에 `--keep-max-target`을 지정해도 타깃 필터가 생기지 않습니다. ID·타깃 이름을 바꿔도 피처 수식이 참조하는 도메인 열 이름은 유지해야 합니다.

추론은 `--model-dir`, `--test-csv`, `--output`이 필수이고 `--sample-submission`, `--batch-size`, `--encoding`이 선택입니다. variant·피처 순서·스케일러·열 이름은 저장된 모델에서 읽습니다.

```text
python train.py --help
python evaluate.py --help
python inference.py --help
```

## 9. 실행 비용과 메모리

fold별 선택은 전역 선택보다 계산량이 큽니다. `I`는 선택 반복 수, `K`는 내부 fold 수, `O`는 외부 fold 수입니다.

| 실행 | FE LightGBM 선택 fit 수 | 기본 앙상블 모델 fit 수 |
| --- | --- | --- |
| train, fold-local | `K × I` | `3 × K` |
| evaluate | `O × K × I` | `O × 3 × K` |
| train, legacy | `I` | `3 × K` |

기본 FE 최종 학습은 **10 × 1,000 = 10,000회**의 선택 학습과 기본 모델 **30회** fit입니다. 외부 5-fold·내부 10-fold·1,000회 선택 평가는 **50,000회** 선택 학습과 기본 모델 **150회** fit입니다. 기본 모델 한 번의 fit은 Bagging·ExtraTrees·RandomForest 각각의 앙상블 학습이며 개별 트리 한 그루가 아닙니다. 메타 선형 모델 fit은 위 횟수와 별개입니다.

baseline에는 LightGBM 선택 비용이 없습니다. 실제 시간은 데이터·CPU·트리 크기에 따라 달라지며 대회 전체 데이터 실행 시간을 측정하지 않았습니다. 먼저 축소 설정으로 실행 경로를 확인하세요.

fold의 전처리를 세 기본 모델이 공유해 선택을 세 번 반복하지 않습니다. fold는 순서대로 학습합니다. 기본 모드의 추론은 fold 예측을 누적 평균하여 fold 수만큼 예측 배열을 복제하지 않으며, 외부 평가는 각 외부 fold의 모델 사용 후 해제합니다.

**저장된 전체 fold 모델은 여전히 메모리에 올라갑니다.** `--batch-size`는 변환·추론 중간 배열만 줄입니다. CSV 스트리밍이나 모델을 디스크에서 하나씩 읽는 기능은 아닙니다. 입력 CSV도 전체를 메모리에 읽습니다. worker를 늘리면 속도뿐 아니라 메모리·프로세스 오버헤드도 달라집니다.

## 10. 산출물과 무결성

### 학습 결과

| 파일 | 내용 |
| --- | --- |
| `model.joblib` | fold별 전처리·기본 모델·선형 메타 모델 |
| `training_report.json` | 설정, 행·피처 수, fold 필터·선택, OOF 진단, 환경·입력 체크섬 |
| `selected_features.json` | schema v2 객체; scope, fold별 선택과 참고용 합집합 |
| `oof_predictions.csv` | ID·타깃과 기본 모델 OOF 예측 3열 |
| `feature_importance_fold_01.csv` 등 | fold-local FE의 fold별 평균 gain |
| `feature_importance.csv` | legacy FE의 전역 평균 gain |
| `manifest.json` | 산출물 파일명·크기·SHA-256 |

baseline은 중요도 CSV를 만들지 않습니다. `selected_features.json`은 v1의 단순 목록이 아닙니다. `scope="per-fold"`이면 `selected_features_by_fold`가 실제 입력 순서이고 합집합 `selected_features`는 참고용입니다. legacy의 `scope="shared"`는 전역 선택 열입니다.

추론 객체에서 OOF dataframe·예측·fold 인덱스 등 진단을 분리했습니다. 진단 CSV에는 ID와 정답이 포함되므로 모델 폴더 공유 시 이를 고려하세요. 로드한 객체는 추론용이며 재저장에는 원래 학습 객체의 진단 데이터가 필요합니다.

같은 파일시스템의 임시 폴더에서 전체 파일을 완성한 뒤 최종 경로로 게시합니다. POSIX는 디렉터리 rename을 사용합니다. Windows에서 기존 빈 폴더를 사용할 때는 마지막 단계에만 제거하고 게시 실패 시 복원합니다. 기존 산출물이 있는 경로는 덮어쓰지 않습니다. 학습 CSV 체크섬이 실행 중 바뀌면 잘못된 입력 이력을 남기지 않도록 게시를 취소합니다.

로드 시 manifest의 크기·체크섬, JSON 형식, 버전, 설정·피처 메타데이터, fold 수·스케일러·모델 구조를 검증합니다. **체크섬은 손상 탐지 수단이며 출처를 인증하지 않습니다.** joblib은 pickle 기반이므로 직접 만들었거나 신뢰하는 모델만 로드하세요.

### 평가 결과

| 파일 | 내용 |
| --- | --- |
| `outer_predictions.csv` | 원래 순서의 ID·타깃·외부 예측·fold 번호; group 사용 시 group 포함 |
| `evaluation_report.json` | 전체·fold별 MAE/NMAE, 내부·외부 설정, 행 수·분할·환경 정보 |
| `manifest.json` | 평가 산출물 SHA-256 체크섬 |

사용자 지정 ID·타깃·그룹 이름이 `prediction`·`outer_fold`와 겹치면 `_1` 같은 접미사를 붙여 기존 값을 보존합니다. 실제 열 이름은 `evaluation_report.json`의 `prediction_column`·`fold_column`에 기록하며, OOF 열은 학습 보고서의 `oof_columns`에 기록합니다.

평가 폴더는 추론 모델 폴더가 아닙니다. 원본 NMAE 정의는 `mean(abs(y - prediction)) / mean(abs(y))`입니다. 분모가 0이면 해당 NMAE는 정의되지 않아 `null`로 기록하며 MAE와 구분합니다.

## 11. 재현성·테스트·한계

기본 모드의 LightGBM은 `deterministic=True`, `force_col_wise=True`를 사용합니다. 평균 gain 동률은 이름순 결과를 안정 정렬합니다. worker 1, Python·NumPy·모델·분할·표본 seed를 명시하고 패키지 버전, 플랫폼, threadpool, 시작 시 `PYTHONHASHSEED`를 보고서에 기록합니다.

hash seed는 Python 시작 시 결정됩니다. v2는 실행 중 해당 환경변수를 덮어써 현재 프로세스가 바뀐 것처럼 처리하지 않습니다. 명시하려면 실행 전에 설정하세요.

PowerShell:

```powershell
$env:PYTHONHASHSEED = "42"
python train.py --variant baseline --train-csv data/train.csv --output-dir artifacts/baseline_hash42
```

Bash:

```bash
PYTHONHASHSEED=42 python train.py --variant baseline --train-csv data/train.csv --output-dir artifacts/baseline_hash42
```

같은 seed만으로 OS·버전·수치 연산 구현이 다른 환경의 비트 단위 동일성을 보장하지는 않습니다. 모델 로드는 scikit-learn 버전이 학습 때와 정확히 같아야 진행하고 Python·NumPy·pandas·SciPy·joblib 차이는 경고합니다. 학습 환경 전체를 유지하세요.

테스트는 표준 라이브러리 unittest를 사용합니다. pytest는 필요하지 않습니다.

```text
python -m unittest discover -s tests -v
```

합성 데이터에서 원본 피처 셀·legacy 계산 비교, 실제 LightGBM 선택, 누수 경계, group 분리, 필터 옵션, 저장 전후·새 프로세스 추론, 입력 예외를 검증합니다. 원본 셀 비교는 포함된 신뢰 가능한 추출본의 제한된 계산 셀을 실행하므로 이를 임의 코드로 교체하지 마세요. **최종 통합 실행은 89개 테스트 모두 통과했으며 실패·생략은 0개입니다.** 자세한 범위·환경은 `VALIDATION.md`에 기록합니다.

원본 대회 데이터·당시 환경·과거 제출 CSV가 없어 실제 전체 학습, 리더보드 점수, 과거 결과의 동일성, v2 성능 향상은 확인하지 않았습니다. 수정으로 확보한 것은 검증 데이터의 학습 노출을 제한하는 구조와 오류 탐지이며, 예측 품질 향상 여부는 별도 평가해야 합니다.

## 공식 참고 문서

- [scikit-learn KFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.KFold.html)
- [scikit-learn GroupKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html)
- [scikit-learn 데이터 누수](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage)
- [scikit-learn 모델 저장과 호환성](https://scikit-learn.org/stable/model_persistence.html)
- [LightGBM LGBMRegressor](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html)
- [LightGBM deterministic](https://lightgbm.readthedocs.io/en/stable/Parameters.html#deterministic)
- [LightGBM gain 중요도](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html#lightgbm.Booster.feature_importance)
