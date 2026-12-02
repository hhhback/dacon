# v2 검증 기록

검증일: 2026-12-03 (사용자 시간대 기준)

## 결과

| 항목 | 결과 |
| --- | --- |
| wind-speed 단위·회귀 테스트 | 24개 통과 |
| book-rec 단위·회귀 테스트 | 28개 통과; 실제 PyArrow 저장/재로딩과 CLI 포함 |
| 합계 | 52개 통과, skip 없음 |
| Python 구문 검사 | 실행 코드와 테스트 24개 `.py` 모두 AST 파싱 성공 |
| Colab/IPython 제거 | 실행용 `.py`의 Colab import·mount·경로·노트북 magic 0건 |
| 원문 보존 | 두 참조 `.txt`, 두 requirements.txt, SOURCE_MANIFEST.json은 v1과 바이트 동일 |
| 변경 파일 범위 | `.py`와 README·리뷰·검증 문서 `.md`만 추가/수정 |

최종 ZIP을 별도 디렉터리에 풀어, 그 안의 테스트를 프로젝트 외부 작업 디렉터리에서 다시 실행했습니다. 임시 CSV·모델·테스트 실행 캐시는 ZIP에 포함하지 않습니다.

## 풍속: 검증과 선택의 분리

- safe 모드는 매 fold의 학습 행에서만 encoder/scaler를 fit합니다. 저장된 각 fold scaler의 통계가 해당 학습 행으로 직접 계산한 값과 일치하는지 확인했습니다.
- outer holdout의 정답만 변경해도 선택 모델과 development OOF 점수는 바뀌지 않고 holdout 평가 점수만 변하는 회귀 테스트가 통과했습니다.
- 보고하는 validation_model_names가 selected_model_names와 일치하고, 선택 조합으로 직접 재계산한 holdout MAE와 보고 값이 일치합니다.
- standard와 실제 RobustScaler, 미관측 시간대 처리, 양수·유한 타깃 조건을 검사했습니다.
- 동일 입력·단일 worker로 재학습한 예측과 저장/재로딩·배치/비배치 예측을 비교했습니다.
- notebook 프로토콜은 원본 알고리즘의 독립 전사본과 비교했습니다. standard/best_n=2와 robust→MinMax/best_n=1에서 원문의 모델 선택·평가·제출 예측을 검사합니다.

## 풍속: 실제 CLI 통합 실행

합성 학습 데이터는 72행·36개 고유 timestamp 그룹입니다. 그룹 크기를 다르게 만들고 입력 순서를 섞었으며, 연도 경계를 지나는 timezone-aware ISO 시각을 사용했습니다. 테스트는 미래 6행을 다른 순서로 배치하고 새 시간대 범주를 포함했습니다.

실행 설정: protocol=safe, split=time, cv=3, best_n=2, scaler=robust, seed=42, n_jobs=1, gap_groups=1, 학습 시 predict_batch_size=2.

확인한 결과:

- timestamp 기준 학습 정렬과 같은 timestamp 그룹 보존.
- 모든 development/final fold의 train_end < validation_start.
- gap_groups=1 유지 및 초기 미예측 OOF 행의 제외.
- 최종 메타 학습 54행, 초기 OOF 미예측 18행 제외.
- 학습 CLI가 생성한 제출 값과, 별도 프로세스의 추론 CLI가 batch_size=1로 생성한 값이 정확히 일치.
- 테스트 입력 ID·행 순서 및 숫자로 보이는 ID의 앞자리 0 보존.
- actual scaler가 RobustScaler임을 metadata에서 확인.
- time 모델의 학습 cutoff 이하 시각, 잘못된 ISO/부분 날짜/숫자 epoch/혼합 timezone 입력 거부.
- 분석 CLI가 train_info.txt, train_head.csv, target_histograms.png를 정상 생성.

리뷰 중 별도로 재현한 다음 오류도 수정 후 다시 확인했습니다.

1. 손상 joblib의 KeyError/UnpicklingError가 명확한 ValueError로 변환됩니다.
2. model.joblib와 model.joblib/metrics.json처럼 부모·자식 관계인 출력 경로가 학습 전에 거부됩니다.
3. 저장된 fold scaler의 차원을 8에서 7로 바꾼 잘못된 모델이 로딩/검증에서 거부됩니다.

## 도서: 실제 CLI 통합 실행

합성 train 4행·test 3행에 결측치, train/test 중복 인덱스, test의 기존 평점, test 전용 열, 선행 0이 다른 ID를 포함했습니다. id_dtype=string과 hash_inputs 옵션으로 실제 Parquet와 JSON을 생성했습니다.

원문의 pandas 계산과 비교한 항목:

- train 열 순서·전체 값·중복 인덱스·test 평점 -9.
- marker를 추가한 뒤의 train/test shape.
- 결측치 수와 User-ID/Book-ID/Location 고유값 수.
- Age.describe().round(2).
- `001`과 `1`을 구분하는 문자열 ID와 실제 입력 바이트의 SHA-256.

기본 infer 정책의 원문 동등성은 별도 단위 테스트로 확인했습니다. 추가 회귀 테스트는 header-only·전체 결측·문자열·무한대 통계, CSV 중복/빈 헤더·과다 필드·깨진 따옴표, 상대 경로/홈/링크 충돌, 기존 출력 보호, 직렬화 실패와 부분 커밋, 파일 생성 경쟁을 다룹니다.

## 검증 환경

| 구성 요소 | 버전 |
| --- | --- |
| Python | 3.12.16 |
| NumPy | 2.3.5 |
| pandas | 2.2.3 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| Matplotlib | 3.10.8 |
| seaborn | 0.13.2 |
| PyArrow | 23.0.1 |

requirements.txt는 기존 설치 범위를 유지한 파일이며 완전한 환경 잠금 파일이 아닙니다. 위 환경 외 모든 버전 조합을 검증한 것은 아닙니다.

## 확인하지 않은 항목

- 실제 대회 데이터의 전체 학습·추론 및 점수 개선.
- 실제 데이터 규모에서의 실행 시간·최대 메모리·OOM 감소율.
- 원래 Colab 환경 또는 원래 submission과의 비트 단위 동일성.
- 추가 timestamp의 실제 의미·관측소 단위 독립성·예측 시점의 날씨 피처 가용성.
- 원본 .ipynb JSON·셀 출력·마크다운·메타데이터의 무결성: 원본 파일이 제공되지 않아 새 노트북을 생성하지 않았습니다.

테스트 통과는 합성 입력에서 명시된 계산·검증·예외 동작을 확인한 결과입니다. 대회 성능 향상이나 모든 실데이터 상황의 성공을 보장하는 의미는 아닙니다.
