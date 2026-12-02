# DACON 대회 코드 아카이브

DACON 대회에 참가하며 작성한 코드·노트북·제출 파일을 보관합니다. 정형 데이터 회귀, 이미지·텍스트 분류, 그래프 기반 추천, LLM 질의응답까지 대회별로 폴더를 나눴습니다.

## 프로젝트

| 폴더 | 대회 · 주제 | 주요 내용 |
|---|---|---|
| LG/ | LG AI Research 자율주행 센서 제품 품질 예측 (2022) | 전처리·피처·스태킹 파이프라인(`pipeline/`)과 실험 노트북(`notebooks/`: TabNet, VAE, PyCaret, 피처 선택) |
| POI/ | 관광지 정보 이미지·텍스트 분류 (2022) | TF 멀티모달 파이프라인(`pipeline/`), 텍스트 정제·증강, MLM 추가 사전학습, KELIP 실험(`notebooks/`) |
| TC/ | 테이블 분류 (2023) | 베이스라인과 피처 엔지니어링 노트북 |
| LGUPLUS/ | LG U+ 콘텐츠 추천 (2022) | 베이스라인, PinSAGE 그래프 설계·학습(`experiment/`), DGL 학습 코드(`code/`) |
| bokchoy/ | 청경채 성장 예측 (2022) | 튜토리얼·베이스라인, 슬라이딩 윈도우 DL, KNN, 플로우 스태킹 |
| article-rec/ | 기사 추천 (2024) | DeepWalk, GraphSAGE(직접 구현·PyG·OGB) 아이템 임베딩 |
| hansol-llm/ | 한솔데코 LLM 대회 (2024 도배 하자 질의응답 · 2025 건설안전 대응책 생성) | 임베딩 유사도 검색, LangChain RAG, 추론 베이스라인, LLM 데이터 증강, 질문 클러스터링(2025) |
| book-rec/ | 도서 평점 예측 (2023) | EDA 노트북 |
| speaker/ | 발화 텍스트 분류 (2022) | 텍스트 전처리·학습 노트북 |
| wind-speed/ | 풍속 예측 (2023) | 스태킹 노트북 |
| chatgpt-contest/ | 월간 데이콘 ChatGPT 활용 AI 경진대회 (2023) | 데이터 탐색 노트북 |

각 대회 폴더의 README.md에 파일별 내용과 **직접 구현 / 튜토리얼 기반 / 예제 기반 수정** 구분을 정리했습니다(LG/, POI/, LGUPLUS/, bokchoy/, article-rec/, hansol-llm/).

2026-12-02에 Colab 경로를 걷어내고 노트북 로직을 실행 가능한 파이썬 모듈로 옮겼습니다. 원본 `.ipynb`는 그대로 두었습니다.

| 폴더 | 추가된 실행 코드 |
|---|---|
| LG/pipeline/src/ | `preprocess.py`·`feature.py`·`model.py`·`train.py`·`inference.py`·`utils.py` (argparse CLI) |
| hansol-llm/src/ | `embeddings.py`·`rag.py`·`augment.py`·`inference.py`·`question_clustering.py` 등 8개 모듈 |
| article-rec/ | `train.py`·`inference.py` + `src/` 12개 모듈, `tests/` 6개 |
| bokchoy/ | `train.py`·`inference.py` + `src/` 19개 모듈, `configs/` preset 8종, `tests/` 19개 |
| TC/ | `train.py`·`evaluate.py`·`inference.py` + `src/` 11개 모듈, `tests/` 12개 |
| speaker/ | `preprocess.py`·`train.py`·`inference.py` + `src/` 11개 모듈, `tests/` 8개 |
| wind-speed/ | `train.py`·`inference.py`·`analyze.py` + `src/wind_speed/` 10개 모듈, `tests/` 2개 |
| book-rec/ | `analyze.py` + `src/book_rec/` 4개 모듈, `tests/` 3개 (EDA 범위만 존재) |

## 코드 읽기 순서

### LG 제품 품질 예측

1. LG/pipeline/src/preprocess.py — 입력 전처리
2. LG/pipeline/src/feature.py — 피처 처리
3. LG/pipeline/src/model.py — 교차 검증과 스태킹
4. LG/pipeline/src/train.py — 학습
5. LG/pipeline/src/inference.py — 저장된 모델 추론

[당시 실행 환경과 명령](LG/pipeline/README.md)을 함께 참고하세요. train.sh에는 기존 model 디렉터리 삭제가 포함되어 있어 재학습 동작을 확인한 뒤 실행해야 합니다. 파이프라인 이전의 모델 탐색은 LG/notebooks/에 있습니다(01_tutorial → feature_selection → y_regression → vae / tabnet).

### POI 분류

POI/pipeline/config.py, data_loader.py, model.py, main.py에서 설정부터 학습까지 읽을 수 있습니다. run.sh는 Linux 환경의 readlink 명령을 사용합니다. 노트북은 01_preprocess_text → 02_modeling → MLM / mlm_final 순서이고, experiments/에 이전 버전, pretraining/에 한국어 BERT·KcELECTRA 사전학습·미세조정 실습이 있습니다.

### 테이블 분류

TC/basline.ipynb와 TC/Feature_Engineering.ipynb에 베이스라인과 피처 엔지니어링 과정이 있습니다.

### LG U+ 추천

LGUPLUS/experiment/의 01_Preprocess → 02_Pinsage_graph_design → 03_Pinsage_train 순서로 읽습니다. builder.py, layers.py, sampler.py, evaluation.py는 [DGL PinSAGE 예제](https://github.com/dmlc/dgl/tree/master/examples/pytorch/pinsage)를 바탕으로 대회 데이터에 맞게 고친 코드입니다.

### 한솔 LLM

hansol-llm/no-fine-tuning-with-only-embedding-sims.ipynb(학습 데이터 유사 질문 검색)와 no-fine-tuning-with-rag.ipynb(FAISS + LLM RAG)가 핵심입니다. API 키는 `<REDACTED>`로 바꿨으므로 실행하려면 본인 키를 넣어야 합니다.

## 재현 조건

원본 데이터와 학습된 모델은 포함하지 않았습니다. 각 대회의 데이터와 당시의 의존성 환경을 별도로 준비해야 합니다. 노트북 대부분은 Google Colab과 Google Drive 경로(`/content/drive/...`)를 전제로 작성되어 경로를 바꿔야 실행됩니다. requirements의 일부 버전은 오래된 환경을 전제로 하므로 현재 Python에서 설치가 보장되지 않습니다.

제출 CSV는 당시 산출물입니다. CSV 파일만으로 리더보드 점수나 순위를 입증할 수 없으며 이 저장소에서 확인되지 않은 성과를 기재하지 않습니다.

## 검증 범위

2026-11-30에 Python 파일의 구문과 파일 구성을 확인했습니다. 노트북의 저장된 출력은 과거 실행 기록이며, 데이터가 필요한 전처리·학습·추론, GPU 실행과 노트북 전체 재실행은 수행하지 않았습니다.
