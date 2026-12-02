# 기사 추천 · 그래프 임베딩

DACON 기사 추천(2024) 대회 코드입니다. 사용자–기사 상호작용 그래프에서 DeepWalk와 GraphSAGE로 아이템 임베딩을 학습하고 유사도로 추천합니다.

## 구성

| 파일 | 내용 | 구분 |
|---|---|---|
| GraphSAGE.ipynb | 이웃 샘플링·집계를 직접 구현한 GraphSAGE와 임베딩 시각화(t-SNE) | 직접 구현 |
| DeepWalk.ipynb | 랜덤 워크 + Word2Vec 아이템 임베딩, FAISS 검색 | 직접 구현 |
| GraphSAGE_pyg.ipynb | PyTorch Geometric SAGEConv 비교 실험 | 직접 구현 |
| GraphSAGE_ogb_scratch.ipynb | OGB 데이터로 GraphSAGE 동작 확인 | 직접 작성 |
| text_embedding_recomm.ipynb | 기사 텍스트 임베딩 기반 추천 실험 | 직접 구현 |

같은 알고리즘을 공부용으로 구현한 노트북은 [recsys-gnn-from-scratch](https://github.com/hhhback/recsys-gnn-from-scratch)에 있습니다.

## 실행 조건

Google Colab에서 작성했고 대부분 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 원본 데이터와 학습된 모델은 포함하지 않았습니다. API 키·토큰은 `<REDACTED>`로 바꿨습니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다. 리더보드 점수·순위는 이 저장소에서 확인되지 않아 기재하지 않습니다.

## 파이썬 모듈 (`src/`, `train.py`, `inference.py`)

위 노트북의 실제 코드를 Colab 경로 없이 실행할 수 있도록 옮긴 버전입니다. 원본 `.ipynb`는 그대로 두었습니다.

| 경로 | 내용 |
|---|---|
| `train.py` | 모델별 학습·임베딩 추출 CLI (`deepwalk`, `text`, `graphsage`, `graphsage-pyg`, `ogb`) |
| `inference.py` | 사용자별 추천 CSV, 기사 간 유사도 CSV 생성 |
| `src/deepwalk.py` | 기사→사용자→기사 랜덤 워크, Word2Vec 학습, 체크포인트 |
| `src/text_embedding.py` | 원본 텍스트 구성과 MiniLM 임베딩 추출 |
| `src/sampling.py`, `src/graphsage.py` | 직접 구현 GraphSAGE의 이웃·negative 샘플링, 모델·손실·학습 |
| `src/pyg_data.py`, `src/graphsage_pyg.py`, `src/ogb_scratch.py` | PyG 사용자·기사 그래프 구성, SAGEConv 학습, OGB scratch 준비 |
| `src/retrieval.py` | 사용자 평균 벡터, FAISS/NumPy 검색, 추천 후처리 |
| `src/artifacts.py`, `src/data.py`, `src/utils.py` | 저장·복원, 입력 검증, 시드·device·로그 |
| `tests/` | 검색·입출력·샘플링·CLI 테스트와 선택적 모델 통합 테스트 |

보존한 설정, 원본 대비 수정한 실행 오류, 실행 예시, 테스트 결과는 `src/README.md`에 정리했습니다. 설치 의존성은 `src/README.md`의 설치 절을 참고하세요.
