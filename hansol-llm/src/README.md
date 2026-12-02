# Hansol LLM notebook modules

첨부된 6개 노트북의 실제 코드를 새 Python 모듈로 옮긴 결과입니다.
원본 `.ipynb`는 수정하거나 ZIP에 다시 포함하지 않았습니다.
`src/`를 기존 `hansol-llm/` 아래에 추가하고, 이 README와 의존성 목록을 함께 사용하세요.
기존 저장소에 README나 requirements가 있다면 필요한 내용을 병합하세요.

## 1. 구성과 원본 대응

| 새 파일 | 원본 및 역할 |
| --- | --- |
| `src/__init__.py` | 패키지 선언 |
| `src/common.py` | 입력 검증, 장치 선택, 임베딩 모델 로딩, CSV 저장 |
| `src/prompts.py` | 원본 증강 프롬프트와 RAG 프롬프트 |
| `src/augment.py` | `llm_data_augmentation.ipynb`: 답변 생성·파싱·1회 재시도 |
| `src/embeddings.py` | `no-fine-tuning-with-only-embedding-sims.ipynb`: cosine 최근접 답변·제출 벡터 |
| `src/rag.py` | `no-fine-tuning-with-rag.ipynb`: Q&A 확장·CSVLoader·FAISS·RAG chain |
| `src/inference.py` | 임베딩/RAG 실행 및 `llm_inference_baseline.ipynb`의 KULLM 추론 |
| `src/question_clustering.py` | `2025_question_clustering.ipynb`: 건설사고 전처리·임베딩·유사도 |
| `src/experimental.py` | `test.ipynb`: 최종 ViT와 CLIP 유사도/이미지 방향 CE 실험 |
| `requirements.txt` | 실행에 필요한 패키지 범위 |

여섯 노트북은 서로 다른 실험입니다. 건설사고 분석에는 한솔 Q&A와 다른 CSV가 필요합니다.
증강 결과를 RAG에 자동으로 연결하지 않습니다. 원본 RAG는 원래 답변 5개를 사용합니다.
KMeans 학습, 가중 유사도 합산, LLM 파인튜닝은 원본에서 실행되지 않았습니다.

## 2. 설치

Python 3.10 이상 환경에서 프로젝트 루트를 작업 디렉터리로 사용합니다.

```bash
cd /path/to/hansol-llm
python -m pip install -r requirements.txt
python -m src.inference --help
```

`requirements.txt`는 호환 범위이며, 전체 설치를 검증한 lock 파일은 아닙니다.
CUDA용 PyTorch는 사용 환경에 맞게 설치하세요. FAISS는 CPU 패키지를 사용하며,
원본의 정규화 없는 기본 L2 검색을 유지합니다. GPU FAISS를 이미 사용한다면
CPU/GPU FAISS 패키지를 중복 설치하지 않도록 의존성을 조정하세요.
모델 로딩은 해당 기능을 실행할 때 수행합니다. `--device auto`는 CUDA 우선이며
CPU 실행도 선택할 수 있습니다. 실제 5.8B/7B 모델 실행에는 충분한 메모리가 필요합니다.

## 3. 입력 스키마

| 작업 | 필요한 열 |
| --- | --- |
| RAG/임베딩 학습 CSV | `질문_1`, `질문_2`, `답변_1`~`답변_5` |
| 증강 학습 CSV | 위 열 + `id`, `category` |
| RAG/임베딩 테스트 CSV | `id`, `질문` |
| sample submission | `id` + 임베딩 차원만큼의 벡터 열 |
| 건설사고 학습 CSV | `사고원인`, `공종`, `작업프로세스`, `인적사고`, `물적사고`, `장소`, `사고객체`, `부위`, `재발방지대책 및 향후조치계획` |
| 건설사고 테스트 CSV | 위 8개 입력 열; 타깃은 불필요 |

## 4. 임베딩 최근접 답변과 submission

```bash
python -m src.inference embedding \
  --train-csv /path/to/open/train.csv \
  --test-csv /path/to/open/test.csv \
  --sample-submission /path/to/open/sample_submission.csv \
  --output-csv /path/to/outputs/submission.csv \
  --answers-csv /path/to/outputs/answers.csv \
  --device auto
```

모델 기본값은 `distiluse-base-multilingual-cased-v1`입니다.
`--seed 42`를 추가하면 답변 선택용 Python RNG를 고정합니다. 기본은 원본처럼 seed 미지정입니다.
이 옵션은 모델/GPU 연산 전체의 결정성을 보장하는 설정은 아닙니다.

보존한 규칙:

- 테스트 질문을 `[?!.]`로 나누며 strip하지 않습니다. 길이 0인 조각만 제외합니다.
- Q1/Q2를 각각 검색하고, 동점이면 Q1을 선택합니다. 처음 두 조각까지만 답변에 사용합니다.
- 최고점 초기값은 0입니다. 모든 점수가 0 이하이면 원본처럼 0번 행을 선택합니다.
- 선택된 행의 원본 답변 5개 중 하나를 무작위로 고릅니다. 두 답변 사이에 구분자를 넣지 않습니다.
- 생성된 답변 전체를 임베딩하여 submission의 벡터 열에 씁니다.

원본은 1원소 ndarray로 답변을 연결했으므로 `encode(answer)[0]`이 정상 경로에서 전체 벡터였습니다.
새 구현은 답변을 문자열로 정리하고 `encode(string)` 전체 벡터를 사용합니다.
검색할 조각이 전혀 없는 질문은 scalar broadcast 대신 명시적인 오류를 냅니다.
답변 열은 위치 대신 이름으로 선택합니다. 제출 행은 `id`로 검증·정렬하며 벡터 차원도 검사합니다.

## 5. RAG 인덱스와 추론

```bash
python -m src.rag \
  --train-csv /path/to/open/train.csv \
  --index-dir /path/to/artifacts/faiss_index \
  --device auto

python -m src.inference rag \
  --index-dir /path/to/artifacts/faiss_index \
  --test-csv /path/to/open/test.csv \
  --output-csv /path/to/outputs/rag_answers.csv \
  --trust-index \
  --device auto
```

`--trust-index`는 직접 생성했거나 신뢰하는 인덱스에 사용합니다.
LangChain의 로컬 FAISS 메타데이터 로더는 pickle 역직렬화 동의를 요구합니다.
새 인덱스는 `metadata.json`에 임베딩 모델을 기록하고 로딩 시 모델 불일치를 검사합니다.
메타데이터가 없는 기존 인덱스는 기본 DistilUSE를 사용하며 `--embedding-model`로 명시할 수 있습니다.

보존한 설정:

- 질문 2개 × 답변 5개로 총 `10 × 학습 행 수` 문서를 만듭니다.
- 순서는 Q1/A1의 모든 행 → Q1/A2의 모든 행 → … → Q2/A5의 모든 행입니다.
- 단일 열 이름 `0`의 CSV를 `CSVLoader`로 읽습니다. 실제 문서의 `0: ` 접두어도 유지합니다.
- 임베딩은 DistilUSE, `normalize_embeddings=False`, FAISS 기본 L2, 검색 `k=4`입니다.
- 생성 모델은 `beomi/llama-2-ko-7b`, `max_new_tokens=512`입니다.
- 검색 문서를 두 줄바꿈으로 연결하고, 원본 한국어 프롬프트를 사용합니다.
- 결과는 원본처럼 `" ".join(chain.stream(question))`으로 합칩니다. 답변만 잘라내는 후처리는 넣지 않았습니다.
- 출력 열은 `id`, `대답`입니다. CSV 저장은 노트북 결과를 재사용하기 위해 추가했습니다.

원본의 LangChain/Transformers 버전이 기록되지 않았으므로 생성 문자열의 완전한 동일성은
보장할 수 없습니다. 특히 `.stream()`의 chunk 경계와 프롬프트 포함 여부가 버전에 영향을 받습니다.
원본과 같은 `langchain_community`의 HuggingFace 어댑터를 사용하며, 이 어댑터는
설치 버전에 따라 deprecation 경고를 표시할 수 있습니다.

## 6. Gemini 데이터 증강

```bash
export GOOGLE_API_KEY="<your-api-key>"
export GEMINI_MODEL="<your-available-gemini-model>"

python -m src.augment \
  --train-csv /path/to/open/train.csv \
  --output-csv /path/to/outputs/train_gemini_answer.csv \
  --audit-json /path/to/outputs/augmentation_audit.json
```

`GEMINI_API_KEY`도 지원하며, `--model` 인자로 환경변수 모델명을 덮어쓸 수 있습니다.
원본은 `google-generativeai`와 `gemini-pro`를 사용했습니다. 현재 구현은 `google-genai`를 사용하고
모델을 명시적으로 받습니다. SDK/모델 교체는 서비스 호환성 변경이며, 과거 생성 답변 재현을 의미하지 않습니다.

프롬프트는 공백과 원문 오타까지 보존했습니다. 다음 처리 순서도 같습니다.

1. 전체 행에 대해 한 번씩 생성합니다.
2. `<sep>`로 나눕니다. strip 전 길이가 3보다 큰 조각만 남깁니다.
3. strip 후 `답변1 : `~`답변5 : ` 문자열을 제거하고 최대 5개를 남깁니다.
4. 정확히 5개가 아닌 행만 한 번 더 생성합니다. 재시도 결과로 교체합니다.
5. 원래 답변 5개 뒤에 생성된 답변을 붙여 `answer_list`로 저장합니다.

원본에서 `generation_config`는 주석 처리되어 있었습니다. 따라서 선언되어 있던
`max_output_tokens=256`, `temperature=1.0`, `top_p=0.7`, `candidate_count=1`을 적용하지 않습니다.
300자 제한도 원본처럼 프롬프트 요청이며 별도 강제 검사하지 않습니다.
Gemini에서 지원하지 않는 과거 `HARM_CATEGORY_DANGEROUS` 항목만 제외하고
나머지 원본 네 카테고리의 `BLOCK_NONE` 설정은 유지합니다.

재시도 후에도 부족하면 실제 생성 개수를 그대로 저장하므로 항상 답변 10개가 되지는 않습니다.
감사 JSON은 원문 응답·시도 횟수·행 위치·오류를 기록합니다.
원본의 `id` 정렬 후 zip 결합은 정렬되지 않은 입력에서 답변이 엇갈릴 수 있어,
원본 행 위치 기준으로 수정했습니다. CSV의 리스트 표현이 필요하면 `ast.literal_eval`로 읽으세요.

## 7. KULLM baseline

첨부에는 `utils/prompter.py`와 `kullm` 템플릿 내용이 없습니다.
템플릿을 임의로 만들지 않았으며, 실제 사용했던 템플릿 파일을 지정해야 합니다.

```bash
python -m src.inference kullm \
  --template-json /path/to/original/templates/kullm.json \
  --input-text "고려대학교에 대해서 알려줘" \
  --device cuda
```

JSON에는 `prompt_input`, `prompt_no_input`, `response_split` 문자열이 필요합니다.
템플릿의 치환 변수는 `{instruction}`, `{input}`입니다. `JsonPrompter`는 이 규약의
호환 어댑터이며, 누락된 원본 Prompter 구현을 검증해서 복제한 것은 아닙니다.
기존 Prompter 객체가 있으면 `KullmBaseline(prompter=original_prompter)`로 직접 주입할 수 있습니다.

모델은 `nlpai-lab/kullm-polyglot-5.8b-v2`, 생성 설정은 `max_length=512`,
`temperature=0.2`, `num_beams=5`, `eos_token_id=2`입니다.
`max_new_tokens`로 바꾸거나 `do_sample=True`를 추가하지 않았습니다.
CUDA에서는 원본처럼 float16을 사용하고, 추가된 CPU 경로는 float32를 사용합니다.

## 8. 질문 클러스터링 노트북의 실제 분석

```bash
python -m src.question_clustering \
  --train-csv /path/to/accident/train.csv \
  --test-csv /path/to/accident/test.csv \
  --output-dir /path/to/outputs/question_analysis \
  --device auto
```

모델은 `ibm-granite/granite-embedding-107m-multilingual`입니다.
원본의 train/test 결측치 처리 차이, 타깃 문장 길이 평균·표본분산·중앙값,
8개 항목별 train/test 임베딩과 train/train cosine 행렬을 유지합니다.
남아 있는 결측치나 비문자열은 임의로 채우지 않고 입력 오류로 알립니다.

가중치는 사고원인 0.45, 공종 0.15, 사고객체 0.15, 나머지 5개 항목 각 0.05입니다.
원본은 이를 선언만 했으므로 실제 계산에 적용하지 않습니다. KMeans도 import만 있었으므로
군집 라벨을 생성하지 않습니다. 출력은 전처리 CSV 2개, 임베딩 NPZ 2개,
유사도 NPZ 1개, 통계·행 위치·모델·가중치 metadata JSON입니다.
유사도는 원본처럼 8개의 dense N×N 행렬이므로 큰 데이터에서는 메모리 사용량이 커집니다.

## 9. 별도 ViT/CLIP 실험

`src.experimental`은 최종 완성된 `VisionTransformer` 정의만 사용합니다.
기본값은 원본의 최종 인스턴스와 같은 입력 256, patch 16, width 256,
layers 6, heads 8, 출력 1024입니다. QuickGELU, float32 LayerNorm,
CLS/position embedding, sequence-first attention, projection을 보존했습니다.

Residual의 in-place 덧셈만 autograd 오류를 피하도록 out-of-place로 바꿨습니다.
`ContrastiveExperiment`는 원본처럼 정규화한 이미지·텍스트 logits와 이미지 방향 CE만 반환합니다.
텍스트 방향 CE나 대칭 평균 loss는 추가하지 않았습니다.
상삼각 mask와 rotary frequency 계산은 별도 함수이며 ViT에 연결하지 않습니다.

## 10. 검증 범위와 참고

검증 환경에는 학습/테스트 CSV, 모델 가중치, API 키, PyTorch/Transformers/FAISS가 없었습니다.
9개 Python 파일의 구문 검사, CLI 도움말 7개 경로, 고정 임베딩·가짜 생성 응답을 이용한
원본 로직 대조 테스트 10개를 통과했습니다. 실제 모델 로딩·GPU forward/backward·FAISS 실행·
Gemini 호출·대회 점수 재현은 검증하지 않았습니다.
검증용 임시 데이터와 bytecode는 배포 ZIP에 포함하지 않습니다.

기술 호환성 참고:

- [Google SDK 안내](https://ai.google.dev/gemini-api/docs/libraries)
- [Google 모델 종료 안내](https://firebase.google.com/docs/ai-logic/faq-and-troubleshooting)
- [Gemini 안전 설정](https://ai.google.dev/gemini-api/docs/safety-settings)
- [LangChain FAISS 구현](https://github.com/langchain-ai/langchain-community/blob/main/libs/community/langchain_community/vectorstores/faiss.py)
- [KULLM 모델](https://huggingface.co/nlpai-lab/kullm-polyglot-5.8b-v2)
