# LG 제품 품질 예측 파이프라인

전처리, 피처 생성, 교차 검증 기반 스태킹과 저장된 모델 추론으로 구성한 대회 코드입니다.

## 파일과 처리 순서

| 경로 | 역할 |
|---|---|
| src/preprocess.py | 원본 입력을 학습·추론용 형태로 전처리 |
| src/feature.py | 피처 처리 클래스 |
| src/model.py | 교차 검증, 스태킹과 평가 지표 |
| src/train.py | 모델 학습과 저장 |
| src/inference.py | 저장된 모델로 예측 생성 |
| src/utils.py | 데이터 분할·변환 등 공통 처리 |
| open/meta/ | 피처 설명 |
| output/ | 기존 제출 CSV |

## 재현 준비

당시 requirements.txt에는 lightgbm 3.3.2, xgboost 1.6.1, catboost 1.0.6 등이 지정되어 있습니다. 원본 데이터, 학습 모델과 호환되는 Python 환경을 별도로 준비해야 합니다.

경로는 모두 CLI 인자로 받습니다. `LG/pipeline` 디렉터리에서 아래 순서로 실행합니다.

    python src/preprocess.py --train-path ./open/train.csv --test-path ./open/test.csv --refine-dir ./refine
    python src/train.py --refine-dir ./refine --model-dir ./model --mode train
    python src/inference.py --model-dir ./model --submission-path ./open/sample_submission.csv --output-dir ./output

최종 제출 파일은 `output/final/submission.csv`입니다.

명령은 실제 데이터와 해당 의존성이 준비된 환경을 전제로 합니다. 현재 공개본에서 학습·추론의 재실행을 확인하지 않았습니다.

## 셸 스크립트의 실행 범위

train.sh는 pyenv 환경을 활성화하고 기존 model 디렉터리를 삭제한 뒤 재학습합니다. 기존 모델을 보관해야 하는 환경에서는 실행 전에 이 동작을 확인해야 합니다. inference.sh는 전처리와 추론을 실행합니다.

## 검증 결과

2026-11-30에 Python 소스 구문과 파일 구성을 확인했고, 2026-12-02 리팩토링(하드코딩 경로 제거·타입 힌트·도큐스트링) 후 `python3 -m py_compile`로 여섯 파일의 구문을 다시 확인했습니다. 기존 제출 파일이나 노트북 출력을 현재 재현된 성능·리더보드 순위의 증빙으로 사용하지 않습니다.
