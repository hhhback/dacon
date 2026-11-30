# LG U+ 콘텐츠 추천 · PinSAGE

DACON LG U+ 아이들나라 콘텐츠 추천(2022) 대회 코드입니다. 시청 이력을 사용자–콘텐츠 이분 그래프로 만들고 PinSAGE로 아이템 임베딩을 학습해 추천합니다.

## 구성

| 경로 | 내용 | 구분 |
|---|---|---|
| baseline.ipynb, experiment/baseline.ipynb | 협업 필터링·implicit 기반 베이스라인 | 직접 구현 |
| experiment/01_Preprocess | 시청 이력 정제, 콘텐츠 텍스트 임베딩(Sentence-Transformer + PCA), FAISS 확인 | 직접 구현 |
| experiment/02_Pinsage_graph_design | 사용자·콘텐츠 노드와 피처를 붙인 DGL 이종 그래프 설계 | 직접 구현 |
| experiment/03_Pinsage_train, eval.py | PinSAGE 학습 루프와 추천 평가 | 직접 구현 |
| code/ | 대회 제출용으로 정리한 전처리·학습 노트북 | 직접 구현 |
| builder.py, layers.py, sampler.py, evaluation.py | 그래프 빌더·PinSAGE 레이어·랜덤워크 샘플러 | [DGL PinSAGE 예제](https://github.com/dmlc/dgl/tree/master/examples/pytorch/pinsage) 기반 수정 |

읽는 순서: experiment/01 → 02 → 03.

## 실행 조건

Google Colab에서 작성했고 대부분 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 원본 데이터와 학습된 모델은 포함하지 않았습니다. API 키·토큰은 `<REDACTED>`로 바꿨습니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다. 리더보드 점수·순위는 이 저장소에서 확인되지 않아 기재하지 않습니다.
