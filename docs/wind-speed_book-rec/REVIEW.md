# 시니어 ML 엔지니어 리뷰와 반영 내용

## 판단

v1은 노트북 계산을 보존하는 모듈화로서는 유효했지만, 풍속 검증 점수를 새 데이터 성능으로 해석하기에는 전처리·모델 선정·분할에 개선할 부분이 있었습니다. v2는 원래 피처·기본 모델·로그 타깃 stacking 구조를 유지하면서 검증 프로토콜을 수정합니다. 원문 수치 비교가 필요할 때만 명시적으로 `notebook` 모드를 사용합니다.

도서 코드에는 모델 학습이 없습니다. 데이터 병합을 모델 파이프라인으로 확장하지 않고 입력·출력 신뢰성과 분석 메모리를 개선했습니다.

## wind-speed

| 중요도 | v1 문제 | v2 반영 |
| --- | --- | --- |
| 높음 | 내부 CV 전에 전처리를 학습하여 검증 fold 통계·범주가 전처리에 포함됨 | fold 학습 행에서만 encoder/scaler fit; 해당 상태를 해당 모델과 함께 저장 |
| 높음 | 마지막 fold의 holdout 점수로 모델 선택 후 같은 holdout 평가 | development의 유효 OOF MAE로만 모델 선택; outer holdout은 선택 조합 평가에 사용 |
| 높음 | best_n<3에서도 보고 점수가 세 모델 전체의 점수 | safe의 validation_selected_models_mae와 validation_model_names가 실제 선택 조합을 나타냄 |
| 높음 | 시간 의존 데이터를 항상 무작위로 나눔 | 실제 timestamp를 명시한 경우 같은 시각 그룹 유지·확장 학습 구간·group gap 적용 |
| 높음 | 순방향 CV 초기 행에는 OOF가 없음 | NaN으로 남기고 유효 마스크로 모델 선정·메타 학습에서 제외 |
| 높음 | time 모델의 과거·학습 시점 추론이 미래 정보를 쓸 수 있음 | 모든 추론 timestamp가 전체 학습 cutoff보다 뒤인지 검사 |
| 중간 | robust 옵션이 실제로 MinMaxScaler | safe에서 RobustScaler로 수정; 원문 재현은 notebook 모드에서만 유지 |
| 중간 | 미관측 시간대가 즉시 오류 | safe의 fold별 OrdinalEncoder는 미관측 범주를 -1로 처리; 결측치는 임의 대체하지 않음 |
| 중간 | fold 전체 예측 행렬과 불필요한 검증 모델 보관 | fold 누적 평균·추론 배치, development fold 모델 해제 |
| 중간 | 불완전한 모델 상태 검사 | 포맷·설정·모델 순서·fold 개수·학습 상태·입력 차원·cutoff·실행 버전 검증 |
| 중간 | pandas 헤더 변경·암묵적 인덱스 추론, ID 앞자리 0 소실 | 원시 헤더 검사·과다 필드 오류·ID 문자열 읽기 |
| 중간 | 자동 덮어쓰기와 부분 파일 | 기본 덮어쓰기 거부, 명시적 overwrite, alias/출력 경로 검사, 파일별 원자적 저장 |

### 시간 검증의 범위

명시 timestamp가 없으면 시간 순서를 알 수 없습니다. 제공된 코드의 월·일·시간대만으로 연도와 실제 기록 순서를 확정할 수 없어 기본 random 모드를 시간 검증이라고 설명하지 않습니다. time 모드는 별도 전체 시각 열이 필요합니다.

같은 timestamp의 행은 하나의 그룹으로 처리합니다. gap_groups는 관측된 고유 시각 그룹 개수이며, 불규칙 관측에서는 그룹 수가 같아도 실제 기간이 다를 수 있습니다. 동일한 기간의 fold 점수 비교나 특정 시간 길이의 예측 horizon을 자동 보장하지 않습니다.

OOF 초기 미예측 행은 메타 모델 학습에서 제외하지만, 이후 fold의 기본 모델 학습에는 과거 자료로 사용합니다. 전체 데이터 최종 재학습에서는 holdout 행도 사용할 수 있습니다. 검증 점수는 그 재학습 이전 development/holdout 분할에서 계산한 값입니다.

날씨 피처가 예측 요청 시점에 관측 가능한지는 데이터 제공 조건을 별도로 확인해야 합니다. 시간 순 분할만으로 사후 집계·미래 측정값·정답 공개 지연에 관한 누수를 자동 해결하지는 못합니다. 관측소·개체 단위 group split도 없으며, 그런 일반화가 목적이면 해당 ID를 확보해 분할 정책을 추가해야 합니다.

### 재현성의 범위

safe CLI 기본값은 seed=42, n_jobs=1이며 fold/model 간 별도 병렬화는 없습니다. 설정, 피처 순서, 모델 파라미터, pandas 행 해시 기반 입력 내용 지문, 실행 버전, 분할 구간과 OOF 유효 행 수를 기록합니다. 행 지문은 CSV 원문 바이트의 SHA-256과는 다른 기록입니다.

라이브러리·플랫폼·BLAS·병렬 실행 방식이 다르면 수치가 달라질 수 있습니다. 로딩 시 버전 차이를 기본 거부하며 우회 옵션이 수치 호환성을 보장하지는 않습니다. v1 직렬화 파일은 v2에서 다시 학습해야 합니다. joblib은 신뢰하는 출처의 모델만 로드하세요.

## book-rec

| 중요도 | v1 문제 또는 경계 조건 | v2 반영 |
| --- | --- | --- |
| 중간 | pandas 처리 후 검사하여 원시 중복 헤더를 놓침 | 원시 헤더 중복·빈 이름 검사 |
| 중간 | 초과 필드가 인덱스 추론·값 잘림으로 처리될 수 있음 | index_col=False와 ParserWarning 오류 처리 |
| 중간 | ID 앞자리 0 소실 가능 | 원문 기본 infer 유지, 선택 string 정책 제공 |
| 중간 | train/test/total 세 프레임 보관 | total과 원문 shape metadata만 보관; 불필요한 깊은 복사 감소 |
| 중간 | 전체 결측 boolean 행렬 생성 | 열별 집계로 일시 메모리 감소 |
| 중간 | 잘못된 출력 경로·alias·덮어쓰기·부분 성공 식별 부족 | 링크/부모 경로 검사, overwrite 방지, 두 파일 준비 후 개별 커밋, 부분 커밋 오류 표시 |
| 중간 | 데이터·옵션·환경 추적 부족 | dtype/옵션/환경/파일 metadata, 선택 SHA-256, 실행 중 일반적인 입력 변경 검사 |
| 낮음 | 빈 자료·문자열/전체 결측/무한대 나이 통계가 모호함 | 명시적 CSV 정책·strict JSON 표현·원문 dtype별 통계 유지 |

### 보존한 의미와 한계

train 열 전체·순서, train/test 행 순서, 겹치는 원본 인덱스, test 평점 -9, data_src, test 전용 열 제외, 기본 결측치 인식, Age.describe().round(2)를 유지합니다. 행을 삭제하거나 Age를 숫자로 강제 변환하지 않습니다. header-only CSV는 0행 데이터로 허용하고 헤더 없는 파일은 오류입니다. 짧은 CSV 행은 원문처럼 결측치로 읽습니다.

난수 연산이 없어 seed 옵션을 추가하지 않았습니다. 시간 순 학습/검증은 모델과 시간축이 정의되어야 적용할 수 있어 원문에 없는 학습·평가·추론 CLI도 만들지 않았습니다.

메모리 중복은 줄였지만 out-of-core 실행은 아닙니다. 입력 CSV와 병합 데이터는 메모리에 올라갑니다. Parquet와 JSON은 파일별로 원자적 커밋을 하지만 두 파일을 하나의 트랜잭션으로 취급하지 않습니다. 실패 시 부분 성공 여부를 오류에 명시합니다.

## 근거와 검증 한계

검토 근거는 포함된 원문 추출본, 이전 배포본, 회귀 테스트와 합성 데이터 실행 결과입니다. 실제 대회 데이터가 없어 MAE 개선·처리 시간·최대 메모리 개선량을 수치로 주장하지 않습니다.

설계 판단은 다음 공식 문서와 대조했습니다.

- [scikit-learn: Common pitfalls / data leakage](https://scikit-learn.org/stable/common_pitfalls.html)
- [scikit-learn 1.8: TimeSeriesSplit](https://scikit-learn.org/1.8/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)
- [scikit-learn 1.8: Model persistence](https://scikit-learn.org/1.8/model_persistence.html)

폴더별 README에는 설치·스키마·CLI 예시·이전 버전과의 동작 차이·테스트 명령을 적었습니다. 이번 실행 결과는 VALIDATION.md에 별도로 기록합니다.
