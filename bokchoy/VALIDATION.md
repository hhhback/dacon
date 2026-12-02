# v2 검증 기록

검증일: **2026-12-03 (한국 시간)**.

최종 전체 실행 결과: **150 tests, 105.287초, OK**. 실패·오류·skip은 모두 0개다. 실제 TensorFlow CPU에서 모델 연산·학습, 별도 프로세스 CLI 추론, 직렬화와 제출 생성을 확인했다. 기존 73개 테스트를 유지·조정하고 새 77개 테스트를 추가했다. 기존 테스트는 원본 정책을 검증하도록 `legacy`를 명시하고 새 테스트는 temporal의 불변 조건을 검증한다.

TensorFlow가 없는 기본 환경에서도 150개를 수집했고 5.949초에 OK, TF 실행 테스트 5개만 skip했다. 배포 검증의 최종 기준은 **실제 TF 포함, skip 없는 150개 실행**이다.

원본 후보를 확인하는 테스트에서 scikit-learn 1.8의 `PassiveAggressiveRegressor` deprecation 경고 1건이 발생했다. 원본 후보 구성을 보존했으며 기존 requirements는 제거 예정 버전인 1.10 미만으로 제한한다. 이는 테스트 실패가 아니다.

## 실제 검증 환경

| 항목 | 버전 |
|---|---|
| Python | 3.12.16 |
| TensorFlow CPU | 2.18.1 |
| Keras | 3.15.1 |
| NumPy | 2.0.2 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| h5py | 3.16.0 |

`tensorflow-cpu==2.18.1`을 검증용 별도 경로에 설치했다. 기존 `requirements-deep.txt`는 `tensorflow==2.18.1`을 지정하며 이번 작업에서 의존성 파일을 변경하지 않았다. 전체 플랫폼·GPU 설치 조합을 검증한 것은 아니다. 검증용 라이브러리, 임시 합성 데이터·weights, 캐시는 배포 ZIP에 포함하지 않는다.

## 테스트별 결과

| 테스트 파일 | 개수 | 검증 내용 |
|---|---:|---|
| `test_artifacts.py` | 14 | 원자적 게시·실패 복구·동시 충돌, 파일 hash/size, 안전한 참조, JSON, provenance |
| `test_config.py` | 8 | 기존 preset·JSON·수치/boolean·독립 mutable 설정 |
| `test_data.py` | 11 | stem 매칭, 중복 header/date, 타깃 검사, 제출 길이·추가 열 |
| `test_data_hardening.py` | 8 | 시간대/숫자 시간, 헤더 경계, 파일명, rate 혼입, 예측 rank/overflow, 저장 롤백 |
| `test_deep_models.py` | 5 | 네 모델 레이어·실제 forward, 학습 1step, weights 왕복, 오류 |
| `test_inference_hardening.py` | 6 | 역직렬화 전 손상 검사, case 메모리 해제, late failure, metadata·참조 검증 |
| `test_neighbors.py` | 5 | 원본 inner product, cosine과 차이, RobustScaler, 동점·k·직렬화 |
| `test_pipeline.py` | 2 | legacy DL/TextCNN2D 실제 CLI 학습→독립 추론, fold 평균, 제출 정합성 |
| `test_preprocessing.py` | 19 | 기존 median/mean, +1일 join, IQR/rank, 제외 순서, 피처·기상 schema |
| `test_stacking.py` | 6 | 원본 OOF concat/mean, best-prefix 선택, seed·scaler·직렬화 |
| `test_tabular_pipeline.py` | 6 | tutorial/flow/neighbors CSV 왕복, template rate 미참조, CLI·artifact |
| `test_targets.py` | 6 | IQR/lower clipping, log1p/expm1, domain·overflow·평균 순서 |
| `test_temporal_config.py` | 3 | temporal 기본값, 모순 설정 거절, cadence·신규 설정 타입 |
| `test_temporal_data.py` | 21 | 정확한 하루, 날짜 join·horizon·history, 학습 전처리 범위, 미래 불변성, weather lag, schema·메모리 |
| `test_temporal_pipeline.py` | 6 | outer 평가·deployment 분리, nested fit 상태, historical guard, 오류 롤백, 실제 TF·독립 CLI·batch 예산 |
| `test_temporal_splits.py` | 7 | 같은 날짜 그룹, warmup, gap/purge, 관측 시각, 긴 horizon, 빈 fold·잘못된 interval |
| `test_temporal_stacking.py` | 7 | inner OOF coverage·raw 메타 라벨, 누수 방지, flow mean, 과거 결측 이력, log 역변환·재현성 |
| `test_temporal_windows.py` | 5 | 과거 배열 수식, 미래 변경 불변성, case 경계, batch 분할, 메모리 사전 검사 |
| `test_windows.py` | 5 | 원본 forward window 수치 일치·remainder·channels·짧은 case |
| **합계** | **150** | **전체 통과, skip 없음** |

## 실행 경로 검증의 범위

### Temporal 학습과 추론

합성 시간 순 CSV의 완전한 하루를 사용했다. 경량 TF fixture는 하루 32관측/45분 간격과 24일의 이력을 갖는 두 학습 case를 사용한다. 실제 TextCNN1D를 outer 2fold, 각 1epoch 학습하고 별도 프로세스에서 저장 artifact로 추론했다. `model.fit()` 호출을 관찰하여 outer 검증 데이터, EarlyStopping, ModelCheckpoint가 사용되지 않는 것을 확인했다. 학습/추론의 날짜 cutoff, 제출 template 보존, 실제 inference batch override가 메모리 예산에 반영되는 것도 확인했다.

CPU tabular 통합 테스트는 nested outer/inner 시간 분할의 피처/IQR/scaler/타깃 상태를 저장 결과에서 검사했다. default deployment 재학습과 명시적 fold 평균을 구별하고, 각 fold의 raw rate 평균과 출력이 일치하는지 확인했다. tutorial/flow 및 명시적 legacy 실행을 모두 검증했다. 잘못된 날짜로 실패할 때 결과 artifact가 게시되지 않는 것도 확인했다.

### 기존 모델·원본 계산 회귀 검사

기존 TextCNN1D와 TextCNN2D CLI 테스트는 합성 3개 학습 case, case별 5·6·5일과 2개 추론 case를 사용한다. 하루 32관측은 legacy에서 명시한 경량 fixture이며 temporal의 1일 cadence 규칙을 우회해 사용하는 것이 아니다. 3개 case fold를 각각 1epoch 학습했다. 학습과 추론은 별도 프로세스다. 전체 fold 예측과 개별 fold 예측의 역변환 후 평균을 비교했다. 시간 문자열·서로 다른 행수·추가 열과 숫자가 아닌 template rate의 무시를 확인했다.

Conv1D, TextCNN1D, TextCNN2D, BiLSTM 네 구조는 실제 TensorFlow forward 및 저장·재로딩을 포함한 모델 테스트로 확인했다. 모든 구조를 temporal 전체 데이터로 장시간 학습한 성능 시험은 아니다. tabular 전체 후보 28개 중 모든 모델을 대회 규모로 학습한 것도 아니다.

### 시간·가용성·장애 조건

미래 sensor 값을 바꿔도 이전 transform/window가 변하지 않는지, 검증 피처/타깃을 바꿔도 앞 학습 fold 상태가 변하지 않는지 검사했다. 3일 horizon에서 validation 관측 시점에 학습 라벨이 이미 가용한지도 확인했다. 기상은 관측일 및 lag, source interval, 날짜 누락·충돌을 검사했으며 실제 외부 기상 원본으로 전체 학습하지 않았다.

같은 크기로 조작된 joblib도 hash에서 실패하고 역직렬화 함수가 호출되지 않는지 확인했다. case별 원본 센서 텐서 해제, 마지막 case 실패 시 partial 제출 부재, CSV 쓰기 실패 시 이전 폴더 복구, lock 충돌, 잘못된 참조를 검사했다. float32 cast와 prediction rounding의 overflow도 테스트했다.

## 재실행 명령

설치된 환경의 프로젝트 루트에서:

```bash
python -m unittest discover -s tests -v
python -m unittest discover -s tests -p 'test_temporal*.py' -v
python train.py --help
python inference.py --help
```

최종 CPU 검증에는 다음 환경을 적용했다. 실행 시간은 이 검증 환경의 관측값이며 성능 보장이 아니다.

```bash
PYTHONHASHSEED=1011 \
TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
CUDA_VISIBLE_DEVICES=-1 TF_CPP_MIN_LOG_LEVEL=2 \
python -m unittest discover -s tests -v
```

## 배포 준비 확인

배포 준비 과정에서 Python 39개 파일을 AST로 파싱하고 실행 Python의 Colab 경로/명령 잔존 여부를 확인했다. README의 학습 예시와 help 명령 12개는 `--print-config` 또는 `--help`로 실제 인자 해석을 확인했으며 문서 내부의 로컬 링크도 검사했다. 실제 데이터를 학습한 예시라는 의미는 아니다. v1의 기존 파일 42개와 v2의 보호 대상인 reference/configs/requirements 14개가 각각 보존되었음을 SHA-256으로 비교했다.

## 검증하지 않은 것

- 실제 대회 CSV·기상 원본 전체 학습, public/private 점수, 과거 checkpoint 출력과 일치 여부.
- 실데이터 전체의 최대 RSS/GPU 메모리·처리량, 다중 프로세스 장기 부하 시험.
- 다른 라이브러리 버전·GPU 장치의 비트 단위 재현.
- 미래 날짜 평가와 별개인 미관측 농장/case 일반화.
- 원본에 없는 이미지 모델 또는 KNN 성장률 규칙.

테스트 통과는 구현·시간 가용성 계약·저장/복구 경로의 검증이다. 예측 성능이 개선됐거나 모든 운영 환경에서 누수가 불가능하다는 주장이 아니다. 타깃 및 기상 자료의 실제 공개 지연은 운영 환경의 계약으로 확인해야 한다.
