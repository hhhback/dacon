# 원본 코드 대응표와 보존 범위

## v2 읽기 안내

이 문서의 노트북별 계산·원본 분할·forward window·전역 전처리 설명은 **원본 및 `--protocol legacy`의 대응 기록**이다. 아래에서 언급하는 “기본”은 최초 모듈화의 원본 비교 기본값이며 v2 기본 실행 정책을 뜻하지 않는다. v2의 회귀 기본은 `temporal`로, 과거 window·학습 구간 전처리·시간 순 분할·관측일 기상을 사용한다. 실행 명령과 현재 기본값은 [README.md](README.md), 새로 수정한 이유와 경계는 [REVIEW.md](REVIEW.md)를 우선한다. 제공된 원본 추출 TXT 및 아래 원본 줄 번호는 바뀌지 않았다.

이 문서는 `hhhback/dacon/bokchoy`의 첨부 코드 추출본을 새 모듈로 옮길 때 무엇을 보존하고 무엇을 수정했는지 설명한다. 아래 줄 번호는 ZIP의 `reference/dacon_bokchoy_actual_code.txt`를 기준으로 한다.

## 1. 제공된 원본의 범위

제공된 파일은 **8개 노트북의 코드 셀을 이어 붙인 UTF-8 텍스트, 총 3,707줄**이다. `.ipynb` 원본, 학습 데이터, 학습된 가중치, 기상 CSV는 첨부되지 않았다.

- `reference/dacon_bokchoy_actual_code.txt`는 첨부 텍스트의 변경 없는 사본이다.
- 추출 텍스트에는 노트북의 출력, 셀 메타데이터 등 전체 원본 정보가 없다. 따라서 이를 원본 `.ipynb`라고 재생성하지 않았다.
- 기존 저장소의 `.ipynb` 파일은 그대로 유지하고 이 패키지의 새 실행 파일과 모듈을 추가하면 된다. 노트북 삭제나 덮어쓰기는 필요하지 않다.
- 새로운 학습 코드에서는 Colab 연결, notebook magic, 셀 내부 패키지 설치, 개발자 PC의 절대 경로, 대화형 plotting, 사용되지 않는 import를 제거했다. 참고용 원본 텍스트에는 이 코드가 그대로 남아 있다.

### 이미지 구현에 대한 확인

첨부 코드에는 이미지 파일 로딩, 이미지 데이터셋, 이미지 전처리 또는 식물 사진을 학습하는 모델이 없다. `PIL`, `cv2`, `imread`, `torchvision`, 이미지 파일 확장자 등의 구현도 없다. 여러 노트북의 PyTorch import와 `device` 선언은 실제 학습에 쓰이지 않으며, 딥러닝 학습은 TensorFlow/Keras로 구현되어 있다.

유일한 `Conv2D` 구현은 `DL_approach_sliding.ipynb`의 **센서 시계열 TextCNN**이다. 입력 형태 `(1440, 29, 5)`는 센서 데이터와 5개 일별 구간을 재배열한 텐서이며 RGB 이미지가 아니다(1551–1575줄). 새 패키지는 이 모델을 보존하고 원본에 없는 이미지 예측 모델을 추가하지 않는다.

## 2. 노트북별 대응

| 원본 노트북과 줄 범위 | 새 실행 설정 | 보존하는 주요 처리와 모델 |
| --- | --- | --- |
| `01_tutorial.ipynb`, 1–362 | `tutorial` | 입력 시간 +1일, 일별 중앙값, 결측값 처리, 일별 `time`, 일부 센서 열 제외, IQR 1.5배 타깃 clipping, 회귀기 OOF 예측을 열로 연결한 LinearRegression stacking |
| `02_baseline.ipynb`, 363–641 | `baseline` | 센서 보간, 일부 열 제외, 1440개 분 단위 관측을 하루로 묶기, IQR 1.5배 타깃 clipping, 5단 Conv1D+BN+ReLU+GAP, 일별 KFold |
| `DL_approach.ipynb`, 642–1191 | `dl` | 공통 센서 열, bfill, 알려진 불완전 날짜 제외, float 센서 선택, scaling, `log1p(rate)`, 3단 TextCNN1D, case 6개 단위 검증 |
| `DL_approach_sliding.ipynb`, 1192–1772 | `sliding` | DL 전처리, 5일 forward window, 원본 배열 배치와 remainder, 센서 TextCNN2D, `log1p(rate)` |
| `DL_approach_sliding_v0.ipynb`, 1773–2373 | `sliding_weather` | 입력 시간 +1일, 외부 기상 CSV 결합, 연·월·경과 관측 번호와 계절 특성, 5일 window, TextCNN1D, IQR 1배 하한 clipping |
| `DL_approach_y_log.ipynb`, 2374–2911 | `y_log` | case별 센서 IQR 3배 이상치 처리, day/minute dense rank, scaling, `log1p(rate)`, BiLSTM128 2단+Dropout0.1 |
| `flow_stacking.ipynb`, 2912–3434 | `flow_stacking` | case별 센서 IQR 3배 처리, 일별 평균, day rank, 타깃 IQR 5배 이상치 처리와 보간, 선택 모델 OOF 평균을 입력으로 하는 LinearRegression |
| `knn.ipynb`, 3435–3707 | `neighbors` | 날짜별 중앙값과 계절 특성, 타깃 상위 6행 제외 후 case 평균, RobustScaler, 정규화 없는 inner product 검색. 생육 예측 모델로 취급하지 않음 |

실행 인자와 설정 파일의 사용법은 `README.md`를 따른다. 이 표의 설정은 하나의 공통 코드 경로를 선택하며 노트북을 복사해서 별도 실행하지 않는다.

## 3. 보존하는 수학과 실험 차이

### 3.1 `tutorial`과 `flow_stacking`은 서로 다른 stacking이다

`tutorial`의 기본 흐름은 다음과 같다(207–333줄).

1. holdout 분할로 기본 회귀기의 순위를 정한다.
2. 각 기본 회귀기의 KFold out-of-fold 예측을 만든다.
3. 선택한 회귀기의 OOF 예측을 각각 하나의 열로 연결한다.
4. 연결한 여러 열에 LinearRegression을 학습한다.

반면 `flow_stacking`은 선택 모델들의 OOF 예측을 **모델 축으로 먼저 평균**한다. 이 평균 예측 한 열에 LinearRegression을 학습한다(3213–3376줄). 여러 모델 열을 그대로 쓰는 일반 stacking으로 통일하면 원본의 수학이 달라지므로 두 집계 방식을 구분한다.

원본 후보 회귀기 목록은 선형 모델, SVR, KNN, 결정트리·ExtraTree, Bagging·ExtraTrees·RandomForest, AdaBoost·GradientBoosting·HistGradientBoosting, XGBoost·LightGBM·CatBoost, MLP의 28종이다. 선택한 후보에 필요한 선택 의존성만 설치한다. 원본의 특정 GPU 번호는 실행 환경과 분리한다.

### 3.2 4개 신경망 구조

| 구조 | 원본의 층 구성 | 근거 |
| --- | --- | --- |
| Conv1D baseline | Conv 채널 `64, 128, 256, 512, 1024`; kernel `7, 6, 5, 4, 3`; stride `5, 4, 3, 2, 1`; 각 BN→ReLU; GlobalAveragePooling1D→Dense(1) | 536–560, 958–989줄 |
| TextCNN1D | Conv 채널 `128, 64, 32`; kernel 4, same, ReLU; 각 MaxPooling1D(2); Flatten→Dense(256, ReLU)→Dense(1) | 992–1008, 2161–2178줄 |
| 센서 TextCNN2D | kernel 높이 `10, 20, 30`, 전체 센서 너비; 분기마다 128 filters; 시간축 전체 max pooling; concat→Flatten→Dropout(0.5)→Dense(1) | 1551–1575줄 |
| BiLSTM | Bidirectional LSTM128(return_sequences=True)→Bidirectional LSTM128→Dropout(0.1)→Dense(1) | 2750–2761줄 |

원본의 `DL_approach.ipynb`와 `DL_approach_sliding_v0.ipynb`에는 이름이 `build_bilstm_model`이지만 본문은 TextCNN1D인 중복 함수가 있다. 이름만 따라 별도 BiLSTM 실험으로 만들지 않는다. 실제 BiLSTM은 `DL_approach_y_log.ipynb`에 있는 구조다.

학습 기본값은 원본의 Adam, CosineDecay(initial learning rate `0.0003`, decay steps `1000`), MSE, batch size 32, 최대 100 epochs, seed 1011을 따른다. baseline의 early stopping patience는 5, 나머지 주요 DL 실험은 10이다. 원본은 baseline에서 KFold 10개를 사용하고 다른 DL 실험에서는 case 목록을 6개씩 나누어 validation case로 사용한다.

### 3.3 baseline에서는 scaler를 적용하지 않는다

`02_baseline.ipynb`는 scaler 인자를 선언하지만 실제 배열에 scaler를 적용하지 않는다(392–428, 460–498줄). 따라서 `baseline` 기본 설정은 `scaler=none`이다. 다른 DL 설정의 StandardScaler와 합쳐 처리하지 않는다.

### 3.4 로그 타깃과 추론 평균

`dl`, `sliding`, `y_log`는 다음 변환으로 학습한다(892, 1445, 2609줄).

```text
y_model = log1p(rate)
rate_fold = expm1(prediction_fold)
rate_final = mean(rate_fold for each selected fold)
```

fold별로 원래 단위로 되돌린 뒤 평균한다. `expm1(mean(prediction_fold))`와는 다른 계산이다. 원본 `DL_approach`의 역변환 누락과 일부 추론의 평균 누락은 실행 코드에서 수정했다.

### 3.5 기상 실험의 타깃 clipping

`DL_approach_sliding_v0.ipynb`는 타깃의 Q1/Q3과 IQR로 하한·상한을 계산하지만, 실제 train에는 **하한 `Q1 - IQR`만** 적용하고 상한 적용 문장은 test target에 쓰여 있다(2060–2066줄).

이 패키지의 `sliding_weather` 기본값은 실제 학습에 사용된 **lower-only IQR 1배 clipping**을 보존한다. 양쪽 clipping을 사용하려면 `--target-clip both` 또는 JSON 설정으로 명시적으로 변경한다. test의 placeholder 타깃은 학습에 쓰거나 clipping할 필요가 없다.

### 3.6 저역통과 필터는 원본에서 실행되지 않는다

일부 노트북에 `--lowpass` 인자와 `scipy.signal` import가 있지만 filtering 연산은 없다. 새 코드에 저역통과 필터를 임의로 추가하지 않는다.

## 4. Sliding window의 정확한 의미

### 4.1 기본 배열 배치는 원본대로 보존한다

원본 함수는 다음 연산을 사용한다(1597–1601, 2205–2209줄).

```python
np.hstack([a[i:1 + len(a) + i - width] for i in range(width)])
```

`a`가 `(days, timesteps, features)`인 3차원 배열이면 `hstack`은 **시간 축인 axis=1로 결합**한다. 이후 `(samples, timesteps, features * width)`로 reshape한다. 2D TextCNN에서는 다시 `(samples, timesteps, features, width)`로 reshape한다.

따라서 이 연산은 날짜를 같은 분 위치의 channel로 단순히 쌓는 연산과 다르다. `np.stack(..., axis=-1)` 또는 feature 축 `concatenate`로 치환하면 원본 값의 순서가 달라진다. 기본 `window_layout=notebook`은 원본의 **hstack→reshape** 배치를 보존한다.

예를 들어 하루가 2개 시점·3개 특성이고 앞선 3일의 값이 0부터 17까지 차례로 들어 있다면, 첫 window의 첫 행은 다음과 같다.

| 연산 | 첫 행 |
| --- | --- |
| 원본 hstack→reshape | `0, 1, 2, 3, 4, 5, 6, 7, 8` |
| 날짜를 feature 축으로 연결 | `0, 1, 2, 6, 7, 8, 12, 13, 14` |

### 4.2 remainder도 일반적인 마지막 값 padding과 다르다

원본은 마지막 reshape window에서 첫 feature 블록을 제외하고 나머지 4개를 `a,b,c,d`로 나눈다. 이후 다음 4개의 배열을 추가한다(1604–1613, 2212–2221줄).

```text
[a, a, b, c, d]
[b, b, b, c, d]
[c, c, c, c, d]
[d, d, d, d, d]
```

이 연산으로 window 생성 전과 같은 개수의 타깃에 예측을 붙인다. `notebook` 배열 배치에서는 이 순서도 보존한다. 기본 case 모드와 case별 추론에서는 width보다 짧은 case에 마지막 window가 존재하지 않으므로 명시적인 오류로 처리한다. fold 모드 학습에서는 case를 연결한 train/validation 구간 각각이 width 이상이어야 한다.

### 4.3 미래 관측을 포함하는 offline window다

원본은 `[day_i, day_i+1, ..., day_i+4]`를 `y_i`에 대응시킨다. 과거 5일만 이용하는 rolling forecast가 아니다. 기본 window 방향을 바꾸지 않으므로 이 실험을 실시간·인과적 미래 예측 모델로 해석하면 안 된다.

### 4.4 기본 case 경계 처리는 수정한다

원본 학습은 fold에 포함된 여러 case의 일별 배열을 먼저 이어 붙인 다음 window를 만든다. 이 때문에 한 case의 마지막 4개 샘플이 다음 case의 데이터를 포함할 수 있다(1630–1644, 2238–2252줄). 반면 원본 추론은 test case마다 window를 만든다.

- 기본 `window_scope=case`는 **case마다 독립적으로** window와 remainder를 만들도록 수정했다.
- `window_scope=fold`는 학습 split에 포함된 case를 연결한 뒤 window를 만드는 원본 방식에 대응하는 선택지다.
- 배열 배치인 `window_layout=notebook`과 case 경계 처리인 `window_scope`는 별개다. 원본 배치를 보존하면서 case 혼합만 방지할 수 있다.

case 독립 처리로 학습 샘플의 값이 바뀔 수 있으므로 기존 학습 결과나 제출 점수가 그대로 재현된다고 보장하지 않는다.

## 5. 실행 오류와 의존성 정리

| 원본 문제 | 원본 위치 | 새 실행 코드의 처리 또는 해석 |
| --- | --- | --- |
| notebook 환경 없이는 `drive.mount`, `%cd`, `%matplotlib`, `%load_ext`, `!mkdir` 등을 실행할 수 없음 | 다수 셀 | Python 모듈·CLI와 일반 파일 시스템 호출로 분리 |
| 파일을 정렬 후 `zip`으로만 묶어 누락·이름 불일치를 검출하지 못함 | 97, 460, 1922, 3561줄의 loader | case 파일명과 날짜·행수를 확인하여 입력/타깃/제출 양식을 연결 |
| baseline의 `CASE_43` 보정이 특정 Windows 경로 문자열과 같을 때만 작동 | 466–467줄 | case 이름에 기반한 명시적인 원본 예외 처리 |
| 센서 feature 수 `29`, `31`, `61`을 고정 | 주요 DL reshape | 학습에서 확정한 feature 목록과 실제 차원을 저장하고 추론에서 재사용 |
| `DL_approach`가 log 타깃 예측을 원래 단위로 되돌리지 않음 | 1166–1168줄 | 로그 타깃 설정에 따라 `expm1` 적용 |
| sliding 학습은 4차원인데 추론은 3차원 입력 | 1643–1644, 1733–1740줄 | 동일한 모델 입력 변환을 학습·추론에 적용 |
| sliding의 미사용 `build_bilstm_model`에 `pool_size=` 빈 인자 문법 오류 | 1583줄 | 중복 미사용 함수 제거, 실제 선택 모델만 공통화 |
| sliding은 fold 목록을 순회하나 마지막 pred만 제출 | 1744–1754줄 | 선택한 저장 fold의 예측을 수집하여 평균 |
| y_log에서 평균을 계산하나 결과를 대입하지 않음 | 2872–2885줄 | fold별 역변환 후 평균한 결과를 제출 |
| v0 추론 셀이 모두 주석 처리됨 | 2321–2373줄 | 저장된 설정·전처리와 동일한 입력 경로로 추론 CLI 제공 |
| v0 평가용 셀이 정의되지 않은 `X_train_df`를 사용 | 2317줄 | notebook 전역 변수에 의존하지 않는 함수 입력 사용 |
| 일부 target의 year를 input 시간 Series에서 복사 | 1944, 3581줄 | 타깃 자체 timestamp에서 날짜 키 생성 |
| concat 이후 bfill·보간이 case 경계를 넘을 수 있음 | 1992–1993, 2602, 3092, 3143, 3611–3612줄 | case 단위 결측값 처리; 남은 결측값을 명시적으로 검증 |
| 제출 길이 `29,35,26,32,37` 하드코딩 | 339–361, 618–640줄 | case별 제출 양식과 실제 예측 개수를 기준으로 저장 |
| 특정 Windows 절대 경로 또는 OS별 문자열 split | 3023, 3423줄 등 | `pathlib.Path`, case stem, CLI 경로 인자 사용 |
| `flow_stacking`의 불완전 날짜 제거를 절대 행번호로 수행 | 3121–3123줄 | 알려진 case·날짜 조건으로 식별; 행번호 의존 제거 |
| Keras callback 목록이 중첩되고 checkpoint 파일 규칙이 버전에 의존 | 582–598, 1080–1098줄 등 | 평탄한 callback 목록과 지원되는 저장 형식 사용 |
| `knn`의 FAISS import가 주석이고 case 수 58 고정 | 3673–3679줄 | 실행 가능한 검색 유틸과 실제 case ID 목록으로 분리 |
| `knn` 마지막 셀의 `temp`가 정의되지 않음 | 3703, 3706줄 | 불완전 탐색 셀은 성장률 추론으로 재해석하지 않음 |

## 6. 검증 수치 재현에 관한 범위

이 작업의 목적은 원본에서 확인되는 모델·전처리·실험 차이를 실행 가능한 형태로 보존하는 것이다. 다음 이유로 기존 notebook의 score 또는 bitwise prediction 일치를 주장하지 않는다.

1. 원본은 여러 실행 오류와 중복 함수, 전역 상태 및 셀 실행 순서에 의존한다.
2. 원본 데이터, 기상 CSV, 저장 checkpoint, 사용 당시 패키지 버전은 첨부되지 않았다.
3. 기본 case 경계 수정, 로그 역변환 복구, 실제 fold 평균 반영은 원본의 일부 출력과 다를 수 있다.
4. 원본에서 지정한 fold 번호 목록 대신 **저장된 fold 전체가 기본 추론 대상**이다. 필요한 경우 CLI에서 사용할 fold를 선택한다.
5. 모델 수학을 유지해도 프레임워크·수치 라이브러리·장치와 난수 연산 차이로 학습 결과가 달라질 수 있다.

### Scaling 범위

원본 주요 DL 실험은 validation fold를 나누기 전에 전체 train 센서에 scaler를 fit한다(914, 1467, 2079, 2650줄). 기본 `scaling_scope=train`은 이 범위를 보존한다. 이 설정의 CV는 validation feature 분포가 scaler 추정에 포함된다.

`--scaling-scope fold`를 선택하면 각 fold의 학습 subset에만 scaler를 fit하고 해당 validation/test에 적용한다. 이 선택은 검증 방법을 바꾸므로 원본 검증 수치와 직접 같다고 해석하지 않는다.

### Feature schema와 결측값의 경계

공통 센서 실험은 학습 파일들의 공통 열에서 schema를 정한다. 기본 float 정책은 학습 case 중 하나 이상에서 float이고 모든 학습 case에서 숫자인 열을 선택한다. 따라서 학습 case 사이의 int/float 차이는 허용하지만 test CSV의 dtype 변화로 학습 차원을 다시 정하지 않는다. 원본이 train과 test를 합친 dtype으로 열을 선택하던 방식과 구분되는 의도적 변경이다. 학습에서 확정한 열 순서는 저장되며 추론에서 그대로 사용한다.

기본 DL의 bfill과 baseline의 보간 후 남는 결측값은 오류로 알려준다. 센서 IQR 이상치 처리 후에는 같은 case 안에서 bfill 후 ffill을 적용한다. 이 ffill은 다른 case의 관측값으로 결측값을 메우지 않으면서 마지막 이상치를 처리하기 위한 명시적인 보완이다. flow의 타깃 이상치 제거 후 보간 역시 case별로 수행하고 양 끝점은 해당 case의 유효값으로만 채운다. 이 보완을 포함한 전처리는 일부 원본 경계값과 달라질 수 있다.

### 평가 표기

`01_tutorial.ipynb`의 `RMSE_all`과 `RMSE_best` 계산은 제곱근이 빠져 있어 사실 MSE×100이다(272–297줄). 새 실행 결과에서는 실제 계산과 맞는 metric 이름을 사용한다. 로그 타깃 실험의 model-space 오차와 원래 `rate` 단위의 오차도 구분해서 해석한다.

원본 tutorial의 후보 점수와 메타 모델 holdout 점수는 `train_df["rate"]`에서 읽은 clipping 전 타깃으로 계산하지만, OOF와 메타 모델은 clipping된 타깃을 학습한다(253–297줄). 새 stacking의 holdout 후보 평가와 모델 수 진단은 모델에 전달한 clipping된 학습 타깃 기준이다. 마지막 fold 대신 fold 평균으로 후보를 평가하는 수정과 함께, 이 차이도 최종 후보 순위에 영향을 줄 수 있다. holdout 진단값은 모델 선정에 사용한 점수이며 독립된 최종 평가값이 아니다.

### 검증 결과의 근거

동봉 테스트는 재배열·전처리·입출력의 주요 불변 조건과 실행 경로를 확인하기 위한 것이다. 실제 대회 데이터로 재학습하거나 기존 제출 점수의 재현을 입증한 결과가 아니다. 수행한 검증과 실행하지 못한 선택 의존성 경로는 `README.md`의 검증 설명을 따른다.
