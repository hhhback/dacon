# LG 자율주행 센서 제품 품질 예측

DACON · LG AI Research 자율주행 센서의 안테나 성능 예측(2022) 대회 코드입니다. 56개 공정 변수로 14개 성능 지표를 동시에 회귀합니다.

## 구성

| 경로 | 내용 | 구분 |
|---|---|---|
| pipeline/src/ | 전처리 → 피처 → 교차 검증 스태킹 → 학습 → 추론 파이프라인 | 직접 구현 |
| notebooks/feature_selection, y_regression, vae, Dense, tabnet | 피처 선택, 타깃별 회귀, VAE 기반 노이즈 처리, MLP, TabNet 실험 | 직접 구현 |
| notebooks/01_tutorial, time_series_visualization | 대회 튜토리얼을 따라 한 베이스라인 | 튜토리얼 기반 |
| notebooks/pycaret, colab_test | AutoML·환경 확인용 짧은 실험 | 직접 작성 |

파이프라인 실행 방법은 [pipeline/README.md](pipeline/README.md)에 있습니다. train.sh는 기존 model 디렉터리를 삭제하므로 확인 후 실행하세요.

## 실행 조건

Google Colab에서 작성했고 대부분 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 원본 데이터와 학습된 모델은 포함하지 않았습니다. API 키·토큰은 `<REDACTED>`로 바꿨습니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다. 리더보드 점수·순위는 이 저장소에서 확인되지 않아 기재하지 않습니다.
