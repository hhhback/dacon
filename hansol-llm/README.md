# 한솔데코 LLM 질의응답

DACON 한솔데코 LLM 대회 코드입니다. 2024년 도배 하자 질의응답에서는 미세조정 없이 검색으로 답을 만드는 방법을, 2025년 건설안전 대응책 생성에서는 질문 군집화를 실험했습니다.

## 구성

| 파일 | 내용 | 구분 |
|---|---|---|
| no-fine-tuning-with-only-embedding-sims | 학습 데이터에서 유사 질문을 임베딩으로 찾아 답변 재사용 | 직접 구현 |
| no-fine-tuning-with-rag | FAISS 검색 + LLM 생성 RAG (LangChain) | 직접 구현 |
| llm_data_augmentation | LLM으로 질문 변형 데이터 증강 | 직접 구현 |
| test | 평가 지표·모델 구성 요소 확인 | 직접 구현 |
| 2025_question_clustering | TF-IDF·임베딩 기반 질문 군집화(KMeans, PCA) | 직접 구현 |
| llm_inference_baseline | 대회 제공 추론 베이스라인 | 튜토리얼 기반 |

## 실행 조건

Google Colab에서 작성했고 대부분 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 원본 데이터와 학습된 모델은 포함하지 않았습니다. API 키·토큰은 `<REDACTED>`로 바꿨습니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다. 리더보드 점수·순위는 이 저장소에서 확인되지 않아 기재하지 않습니다.

## 파이썬 모듈 (`src/`)

위 노트북의 실제 코드를 Colab 경로 없이 실행할 수 있도록 새 모듈로 옮겼습니다. 원본 `.ipynb`는 그대로 두었습니다.

| 파일 | 원본 노트북 |
|---|---|
| `src/common.py` | 공통 입력 검증·장치 선택·CSV 저장 |
| `src/prompts.py` | 증강 프롬프트·RAG 프롬프트 원문 |
| `src/embeddings.py` | no-fine-tuning-with-only-embedding-sims |
| `src/rag.py` | no-fine-tuning-with-rag |
| `src/augment.py` | llm_data_augmentation |
| `src/inference.py` | llm_inference_baseline + 임베딩/RAG CLI |
| `src/question_clustering.py` | 2025_question_clustering |
| `src/experimental.py` | test (ViT·contrastive 실험) |

사용법·보존한 설정·원본 대비 수정 사항은 `src/README.md`에 정리했고, 필요 패키지는 `requirements.txt`에 있습니다.
