# 청경채 성장 예측

DACON 청경채 성장 예측(2022) 대회 코드입니다. 케이스별 생육 환경 시계열로 일별 잎 면적 증가량을 예측합니다.

## 구성

| 파일 | 내용 | 구분 |
|---|---|---|
| DL_approach, DL_approach_sliding(_v0), DL_approach_y_log | 슬라이딩 윈도우 시계열 딥러닝, 로그 타깃 변환 | 직접 구현 |
| flow_stacking | 회귀 모델 다단 스태킹 | 직접 구현 |
| knn | KNN·회귀 앙상블 비교 | 직접 구현 |
| 02_baseline | Keras + W&B 베이스라인 | 직접 구현 |
| 01_tutorial | 대회 튜토리얼 실습 | 튜토리얼 기반 |

## 실행 조건

Google Colab에서 작성했고 대부분 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 원본 데이터와 학습된 모델은 포함하지 않았습니다. API 키·토큰은 `<REDACTED>`로 바꿨습니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다. 리더보드 점수·순위는 이 저장소에서 확인되지 않아 기재하지 않습니다.

## 파이썬 모듈 (`src/`, `train.py`, `inference.py`)

위 노트북 8개의 실제 코드를 Colab 경로 없이 실행할 수 있도록 옮긴 버전입니다. 원본 `.ipynb`는 그대로 두었습니다.

| 경로 | 내용 |
|---|---|
| `train.py` / `inference.py` | `--experiment` preset으로 학습·추론하는 CLI |
| `src/models/deep.py` | Conv1D, TextCNN1D, 센서 TextCNN2D, BiLSTM |
| `src/models/stacking.py`, `temporal_stacking.py` | OOF 회귀 스태킹 (일반/시간 순) |
| `src/preprocessing.py`, `windows.py`, `splitting.py` | 피처 처리, 슬라이딩 윈도우, fold 분할 |
| `src/temporal_*.py` | 날짜 기반 시간 분할·윈도우·누수 없는 전처리(v2 기본) |
| `src/artifacts.py`, `config.py`, `cli.py`, `data.py`, `targets.py`, `neighbors.py` | 저장·설정·입력 검증·로그 역변환·유사 case 검색 |
| `configs/` | baseline, dl, sliding, sliding_weather, y_log, tutorial, flow_stacking, neighbors preset |
| `tests/` | 19개 테스트 모듈 (150개 테스트) |

보존한 계산·수식과 원본 대비 수정 사항은 `SOURCE_MAP.md`, 리뷰에서 찾은 누수·검증 문제와 수정 근거는 `REVIEW.md`, 테스트 결과는 `VALIDATION.md`, 실행 예시는 `src/README.md`에 정리했습니다.

원본 노트북에는 사진을 학습하는 이미지 모델이 없습니다. `DL_approach_sliding`의 Conv2D는 센서 시계열을 (시간, 피처, window)로 다루는 TextCNN이고, `knn.ipynb`에는 성장률 예측 규칙이 없어 유사 case 내적 검색으로 정리했습니다.
