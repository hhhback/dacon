# Article Recommendation v2 — reviewed implementation

첨부된 `dacon_article_rec_actual_code.txt`를 모듈화한 v1을 다시 리뷰한 개선 버전입니다. 원본 `.ipynb`와 v1 배포본은 변경하지 않았습니다. 프로젝트에는 `.py` 파일과 요청한 `README.md`만 포함합니다. 데이터·가중치·캐시 파일은 포함하지 않습니다.

**유지한 원본 동작:** DeepWalk의 CBOW(`sg=0`), Custom/PyG GraphSAGE의 구조와 손실, 텍스트의 패딩 포함 평균, 최종 제출의 seen-item 포함 정책입니다. 계산 순서와 RNG 관리 개선으로 bit 단위 동일성을 보장하지는 않습니다.

## 1. 리뷰 결과와 반영 내용

| 우선순위 | v1에서 확인한 문제 | v2 처리 |
| --- | --- | --- |
| P1 | 잘못된 ID를 `str()`로 바꾸면 `None`/`NaN`도 ID가 됨 | 공통 ID 검증. missing/bool/nonscalar/blank/정규화 후 중복을 거부 |
| P1 | CSV의 실제 `NA`, `NULL` ID가 결측값으로 해석됨 | ID 열만 converter로 읽어 literal ID와 앞자리 0 보존. 텍스트 열의 기존 결측 해석 유지 |
| P1 | 손상된 NPZ/JSON에서 불명확한 오류 | schema·ID 차원·숫자 dtype·shape·JSON object·float32 표현 가능 범위 검증 |
| P1 | 후반 추천 실패가 부분 CSV를 남길 수 있음 | 임시 CSV에 batch별 기록, 모든 batch 성공 후 최종 경로에 반영 |
| P1 | 학습 실패/기존 run 덮어쓰기 시 결과 혼재 | 전체 run staging, 성공 후 교체, 일반 예외 시 이전 run 보존 |
| P1 | 큰 값의 float32 제곱·합에서 overflow | NumPy 검색과 사용자 평균은 float64 누적. FAISS 비정상 score/ID는 명시적 오류 |
| P2 | DeepWalk walk 전체를 Python list로 보관 | 독립 RNG를 사용하는 재반복 가능한 `WalkCorpus` |
| P2 | 사용자 임베딩 전체 U×d와 추천 전체를 먼저 생성 | 사용자 batch 계산 + 결과 iterator + CSV streaming |
| P2 | NumPy 검색이 후보 전체 차이 행렬·전체 정렬 생성 | 후보 block 계산 + partial top-k + 경계 동점 처리 |
| P2 | Custom GraphSAGE가 매 batch 전체 기사 projection | 해당 batch의 unique 기사만 projection, inverse index로 복원 |
| P2 | 텍스트 batch 배열 list와 concatenate의 메모리 중복 | 한 번 할당한 float32 출력 행렬에 순차 기록 |
| P2 | PyG one-hot/padding/stack의 dense 중간 배열 | sparse one-hot에서 최종 node matrix에 직접 기록 |
| P2 | RNG·negative set 순서·모델 revision이 암묵적 | 정렬된 negative pool, 명시적 loader generator/worker seed, `--revision`, `--hash-inputs` |
| P2 | 고정 BFS 반복 제한과 설정 타입 검증 부족 | `--max-sampling-iterations`, bool/비정수 count·seed·학습률 검증 |

원본의 `sg=0`, Tanh, dropout 0.5, loss epsilon 등은 모델 동작을 보존하기 위한 값입니다. 머신 경로 하드코딩과 구분해서 유지했습니다. 원본에 없던 ANN, masked pooling, default seen-item 제외, 자동 양방향 edge는 추가하지 않았습니다.

## 2. 파일 구성

| 파일 | 역할 |
| --- | --- |
| `train.py` | 모델별 실행, input fingerprint, staging, 공통 artifact 저장 |
| `inference.py` | 사용자/기사 추천 CLI, batch CSV 저장 |
| `src/deepwalk.py` | 원본 walk, streaming corpus, CBOW, best checkpoint |
| `src/text_embedding.py` | 원본 텍스트 구성, MiniLM 추출, revision 기록 |
| `src/sampling.py`, `src/graphsage.py` | Custom sampler·모델·loss·학습 |
| `src/pyg_data.py`, `src/graphsage_pyg.py` | PyG 피처·그래프·학습 |
| `src/ogb_scratch.py` | OGB 원본의 데이터/loader 준비 범위 |
| `src/retrieval.py` | exact 검색, block top-k, 사용자 평균과 batch iterator |
| `src/artifacts.py`, `src/data.py`, `src/utils.py` | artifact·입력·검증·시드·저장 처리 |
| `src/__init__.py` | 패키지 버전 2.0.0 |
| `tests/test_core.py`, `tests/test_optional_models.py` | v1 회귀 및 선택적 실제 모델 테스트 |
| `tests/test_embedding_revision.py`, `tests/test_graph_revision.py` | corpus/텍스트/그래프 개선 검증 |
| `tests/test_retrieval_revision.py`, `tests/test_io_revision.py` | 검색 수치·메모리 경계·입출력 실패·CLI 회귀 |

## 3. 원본 기본값과 범위

| 경로 | 유지한 기본값 | 출력/원본 범위 |
| --- | --- | --- |
| DeepWalk | 64 walks/article, 길이 50, 128차원, 300 epochs, CBOW sg=0, window=50, min_count=1, workers=3, seed=22 | epoch loss 차분 최소 checkpoint. 사용자 평균→L2 top50→top5 |
| Custom GraphSAGE | hidden128, `[5,5]`, 2 layers, Adam **1e-5**, 50 epochs, batch128, worker4, seed22 | mean→Tanh, concatenate→Tanh→L2 norm, 원본 sigmoid-log loss. 최소 train loss checkpoint. cosine 기사 top11 |
| PyG GraphSAGE | SAGEConv 2×64, `[10,10]`, Adam **0.01**, 50 epochs, batch256, worker0, ReLU/dropout0.5 | 1-hop positive, 무제한 random negative, logsigmoid loss, 마지막 epoch. L2 기사 top5 |
| 텍스트 | `sentence-transformers/all-MiniLM-L6-v2`, batch64, worker4, max_length512 | 첫 열 이후 문자열 전체, `last_hidden_state.mean(dim=1)` **패딩 포함**, 정규화 없음. 사용자 평균→L2 top50→top5 |
| OGB scratch | `ogbn-products`, sizes `[15,10,5]`, batch1024 | 원본은 데이터/loader 준비에서 끝남. 없는 학습·평가를 만들지 않음 |

DeepWalk/텍스트의 최종 제출 셀은 읽은 기사를 포함합니다. `--exclude-seen`은 별도 선택이며 검색 후보를 얻은 **뒤**에 제외합니다. 언어·작성자 필터를 기본 적용하지 않습니다. GraphSAGE 원본에는 사용자 submission 생성이 없어, `users` 명령은 조회 기사 임베딩 평균을 연결한 추가 기능입니다.

PyG 기본 edge는 **user→article**, 학습 anchor는 **전체 노드**입니다. Zero-degree walk는 설치된 torch-cluster 동작을 따르며, 음수 sentinel이면 오류를 냅니다. `--undirected`는 명시적으로 reverse edge를 추가하는 별도 실험 옵션입니다.

v1에서 수정했던 ID/벡터 오매칭, actual-size adjacency, padding loss mask, global/local negative-root 혼동, PyG 사용자 피처 행 정렬, FAISS k 제한도 유지했습니다.

## 4. 설치

Python 3.10–3.12의 별도 환경을 사용합니다. 다음은 원본의 legacy API를 위한 **설치 예시**이며, 이 작업 환경에서 전체 패키지를 설치·학습 검증한 lockfile은 아닙니다. CUDA/OS가 다르면 PyTorch와 확장 wheel을 함께 맞춰야 합니다.

```bash
python -m venv .venv
```

활성화: macOS/Linux `source .venv/bin/activate`; PowerShell `.venv\Scripts\Activate.ps1`.

```bash
python -m pip install "numpy>=1.24,<2" "pandas>=2,<3" "scipy>=1.10,<1.14" "scikit-learn>=1.2,<2" "pyarrow>=12"
python -m pip install "gensim==4.3.3" "faiss-cpu>=1.8,<2"
```

텍스트/Custom GraphSAGE의 CPU 예시:

```bash
python -m pip install "torch==2.4.1" --index-url https://download.pytorch.org/whl/cpu
python -m pip install "transformers==4.44.2"
```

PyG를 사용할 때만 추가합니다. 아래 wheel은 위 PyTorch 2.4 CPU 환경용입니다.

```bash
python -m pip install "torch-geometric==2.6.1"
python -m pip install "torch-scatter==2.1.2" "torch-sparse==0.6.18" "torch-cluster==1.6.3" -f https://data.pyg.org/whl/torch-2.4.0+cpu.html
```

원본 설치 셀은 Gensim 4.1.2였습니다. 4.3.3 예시는 동일한 라이브러리 버전 재현이 아닙니다. 기존 checkpoint의 재현이 우선이면 생성 당시 환경을 사용하세요. `ogb`는 OGB helper를 사용할 때만 추가합니다.

## 5. 입력 계약

| 인자 | 입력 |
| --- | --- |
| `--view-log` | CSV/Parquet의 `userID,articleID`. PyG는 `userRegion,userCountry`도 필요 |
| `--articles` | 고유한 `articleID`가 있는 기사 표. 텍스트는 기본적으로 첫 번째 열 이후의 문자열 열 전체 사용 |
| `--features` | 텍스트 실행 디렉터리/NPZ 또는 원본 `articleID,textEmbedding` Parquet |
| `--model-dir` | 실행 디렉터리 또는 `embeddings.npz` |
| `--target-users` | 선택 사항. `userID`가 있는 표, 첫 등장 순서로 deduplicate |

로그 중복은 평균과 샘플링의 가중치이므로 유지합니다. Numeric scalar ID는 문자열로 통일하고 변환 후 중복을 검사합니다. 의미 있는 공백을 임의로 제거하지는 않습니다. PyG의 동일 사용자 지역/국가가 충돌하면 임의 선택 대신 오류를 냅니다.

텍스트 열의 숫자를 자동으로 문자열화하지 않습니다. 필요하면 입력을 명시적으로 전처리하거나 `--text-columns`로 문자열 열을 선택하세요. 이 옵션은 원본 입력을 바꾸는 선택입니다.

## 6. 실행 예시

`article-rec`에서 실행하며 `data/`, `runs/`, `outputs/`는 실제 경로로 바꿉니다. 모두 한 줄 명령이라 PowerShell에서도 line-continuation 문법을 바꿀 필요가 없습니다.

### DeepWalk: 기본 학습과 사용자 추천

```bash
python train.py deepwalk --view-log data/view_log.csv --output-dir runs/deepwalk
python inference.py users --model-dir runs/deepwalk --view-log data/view_log.csv --articles data/article_info.csv --output outputs/deepwalk.csv
```

사용자 평균은 전체 학습 vocabulary를 사용하며, 후보는 기사 표와 vocabulary의 교집합입니다. 따라서 DeepWalk 사용자 추천에 `--articles`가 필수입니다. 기존 모델 불러오기:

```bash
python train.py deepwalk --view-log data/view_log.csv --pretrained-model model/DeepWalk.model --output-dir runs/deepwalk_imported
```

기존 모델의 sg/window/dimension을 수정하지 않고 실제 값을 metadata에 남깁니다. 기존 가중치는 복제하지 않고 추천용 벡터를 저장합니다.

### 재현성 설정과 입력 변경 감지

macOS/Linux:

```bash
PYTHONHASHSEED=22 python train.py deepwalk --view-log data/view_log.csv --output-dir runs/deepwalk_repro --workers 1 --seed 22 --hash-inputs
```

PowerShell:

```powershell
$env:PYTHONHASHSEED = "22"
python train.py deepwalk --view-log data/view_log.csv --output-dir runs/deepwalk_repro --workers 1 --seed 22 --hash-inputs
```

기본적으로 입력 파일의 크기/mtime를 학습 전후 비교합니다. `--hash-inputs`는 SHA-256을 기록하고 다시 비교하며, 파일 전체를 두 번 더 읽습니다. 학습 중 파일 변경이 감지되면 결과 run을 반영하지 않습니다. 동일 크기/mtime로 내용을 바꾼 변경은 hash 옵션 없이 완전히 검출할 수 없습니다.

### 텍스트 추출과 추천

```bash
python train.py text --articles data/article_info.csv --output-dir runs/text
python inference.py users --model-dir runs/text --view-log data/view_log.csv --output outputs/text.csv
```

모델이 이미 로컬에 있다면:

```bash
python train.py text --articles data/article_info.csv --model-name models/all-MiniLM-L6-v2 --local-files-only --num-workers 0 --output-dir runs/text_local
```

`--revision`은 Hugging Face commit/tag/branch를 받습니다. 예를 들어 `--revision main`은 유효하지만 고정 버전은 아닙니다. 정확한 재현이 필요하면 실제 모델의 commit SHA를 넣으세요. 요청한 revision과 모델/토크나이저에서 확인 가능한 resolved commit을 metadata에 기록합니다.

**패딩까지 평균하므로 batch64와 입력 순서를 바꾸면 벡터가 달라질 수 있습니다.** v2는 이 원본 동작을 유지합니다. `--num-workers 0`은 출력 순서를 바꾸지 않고 subprocess 사용을 피하는 실행 옵션입니다.

### Custom GraphSAGE

```bash
python train.py graphsage --view-log data/view_log.csv --features runs/text --output-dir runs/graphsage
python inference.py similar --model-dir runs/graphsage --article-id ARTICLE_1993 --output outputs/graphsage_similar.csv
```

원본 Parquet, CPU 디버깅, 엄격한 결정성 설정:

```bash
python train.py graphsage --view-log data/view_log.csv --features data/pp_article_info.parquet --output-dir runs/graphsage_cpu --device cpu --num-workers 0 --seed 22 --deterministic --max-sampling-iterations 1000
```

기사 검색은 기본 cosine top11이며 자기 자신을 포함합니다. 제외할 때만 `--exclude-self`를 사용합니다. 사용자 추천 연결 기능:

```bash
python inference.py users --model-dir runs/graphsage --view-log data/view_log.csv --output outputs/graphsage_users.csv
```

### PyG GraphSAGE

```bash
python train.py graphsage-pyg --view-log data/view_log.csv --features runs/text --output-dir runs/graphsage_pyg
python inference.py similar --model-dir runs/graphsage_pyg --article-id ARTICLE_1993 --output outputs/pyg_similar.csv
```

기본 L2 top5, 원본 방향 그래프입니다. `--undirected`는 모델 입력 그래프 변경임을 이해한 경우에만 사용합니다. 현재 CLI는 저장된 기사 임베딩을 검색하며, 신규 기사를 checkpoint에서 즉석 임베딩하는 inductive serving 경로는 포함하지 않습니다.

### 메모리를 제한한 검색 / seen-item 제외 / 대상 사용자

```bash
python inference.py users --model-dir runs/text --view-log data/view_log.csv --target-users data/sample_submission.csv --output outputs/text_filtered.csv --search-backend numpy --query-batch-size 64 --candidate-block-size 2048 --candidate-k 100 --top-k 5 --exclude-seen
```

`--target-users`, seen 제외, candidate100은 원본 기본값에서 변경한 예시입니다. 후보가 부족하면 기본은 오류입니다. 적은 추천 행을 허용하려면 `--allow-short`를 명시하며 임의 backfill은 하지 않습니다.

사용자 출력은 `userID,articleID` 두 열이고 행 순서가 순위입니다. 파일 확장자는 `.csv`여야 합니다. 입력 파일을 결과로 덮어쓸 수 없습니다.

### OGB scratch의 제공 범위

```python
from pathlib import Path
from src.ogb_scratch import load_ogb_products

setup = load_ogb_products(Path("data/ogbn-products"), seed=22)
# dataset, data, split_idx, evaluator, train_loader가 준비됩니다.
```

데이터가 없으면 OGB가 다운로드할 수 있습니다. 원본에 없는 학습 loop나 article 추천 결과는 추가하지 않았습니다.

## 7. 성능과 메모리: 개선 범위와 한계

A=기사 수, U=사용자 수, E=조회 이벤트 수, d=차원, W=walk 수, L=길이입니다.

| 경로 | v2의 변화 | 남아 있는 비용/차이 |
| --- | --- | --- |
| DeepWalk corpus | `O(A×W×L)` walk list 대신 `O(E+L)` 규모의 인접 목록과 한 walk | 매 epoch 같은 walk를 다시 생성하므로 CPU 작업 증가 가능. 실제 학습 속도 벤치마크 미실행 |
| NumPy 검색 | 후보 블록 C에 대해 `O(C×d+k)` 작업 배열, 전체 후보 정렬 제거 | exact 검색 연산량 자체는 여전히 `O(U×A×d)` |
| 사용자 추천 | 쿼리 `O(batch×d)`와 결과 `O(batch×k)`만 생성·기록 | 입력 pandas 표, grouped history, 전체 기사 임베딩은 메모리에 유지. 완전한 out-of-core 파이프라인 아님 |
| Custom GraphSAGE | 전체 N기사 대신 batch의 B개 unique 기사 projection | 원본 전체 feature matrix는 여전히 device에 존재. B가 N에 가까우면 이득 작고 unique-index 비용 발생 |
| 텍스트 | 한 개의 최종 `A×d` 출력 행렬 | 원본 기사 표/문자열 corpus와 모델 가중치는 유지 |
| PyG one-hot | 최종 dense feature matrix에 직접 채움 | 최종 node feature matrix와 full-graph inference 메모리는 필요 |

NumPy의 거리·norm·평균 누적은 float64로 수행합니다. FAISS는 원본 float32 exact 검색이며 자동 fallback은 없습니다. NumPy tie는 `(score, catalog row)`로 정렬해 block 크기에 관계없이 같지만, FAISS의 동점 순서와는 다를 수 있습니다. 누적 정밀도·연산 순서 변경은 경계 순위를 바꿀 수 있습니다.

## 8. 재현성과 저장 규칙

- DeepWalk는 독립 local RNG를 매 pass 재생성하여 동일한 corpus를 제공합니다. public `random_walk()`는 호환성을 위해 원본처럼 global RNG/list 반환을 유지합니다.
- Custom/PyG loader generator와 worker seed를 명시합니다. 같은 worker 수의 실행 재현성을 돕지만 worker 수·라이브러리·하드웨어가 바뀌면 샘플/수치가 달라질 수 있습니다.
- `--deterministic`는 지원되지 않는 비결정적 PyTorch 연산에서 오류를 냅니다. 속도 저하 가능성이 있으며 완전한 환경 간 동일성을 약속하지 않습니다.
- 기본 모델은 외부 Hub revision이 바뀔 수 있습니다. 필요하면 commit을 고정하고 `--hash-inputs`와 패키지 버전 기록을 함께 사용하세요.
- 새 run은 임시 sibling 디렉터리에서 완성 후 게시합니다. `--overwrite`도 인식 가능한 기존 run에만 허용하며 관계없는 파일이 있으면 중단합니다.
- CSV·checkpoint·NPZ·JSON은 파일 단위 임시 기록 후 교체합니다. CSV의 no-overwrite commit은 같은 파일시스템의 hard link를 사용합니다. 지원되지 않는 파일시스템에서는 명시적으로 실패합니다.
- **기존 디렉터리 교체는 backup/rename 순서이며, 전원 장애까지 보장하는 단일 filesystem transaction은 아닙니다.** 같은 output-dir에 concurrent writer를 실행하지 마세요. 일반 예외에서는 기존 run을 복구합니다. 게시 후 backup 삭제만 실패하면 성공 결과를 유지하고 backup 위치를 warning으로 남깁니다.
- NPZ에 포함된 JSON이 authoritative metadata입니다. standalone `save_embeddings()`의 NPZ/JSON 두 파일은 단일 transaction이 아니며, sidecar 실패를 명확히 보고합니다. 로더는 stale sidecar가 있어도 embedded metadata를 사용합니다.

저장 파일은 `embeddings.npz`, `metadata.json`, 모델별 `deepwalk.model`/`graphsage.pt`/`graphsage_pyg.pt`입니다. v1의 NPZ schema1을 계속 읽을 수 있습니다. DeepWalk 신규 checkpoint는 binary file handle로 한 파일에 저장해 임시 이름의 sidecar 문제를 피합니다. 대신 큰 배열의 별도 sidecar/mmap 이점은 사용하지 않습니다. 기존 sidecar 모델의 로드는 계속 지원합니다.

텍스트 추출은 fine-tuning이 아니며 가중치를 출력 폴더에 복제하지 않습니다. 추천은 NPZ만으로 실행되므로 원본 모델 라이브러리를 다시 불러올 필요가 없습니다.

## 9. 테스트와 실제 검증 범위

```bash
python -m unittest discover -s tests -v
python -m compileall -q src train.py inference.py tests
```

최종 실행 결과: **85개 발견 / 75개 통과 / 10개 skip**.

실행한 검증: 기존 회귀, 반복 corpus 동일성·RNG 독립성, 300만 walk corpus의 prefix만 생성하는 메모리 검사, 텍스트 조합, 그래프 입력 경계/negative pool 순서, sparse one-hot 정렬, dense 수치 기준과 block 검색 일치, 동점/극값/0벡터, batch laziness, 입력 NA/NULL, 손상된 NPZ, 저장 실패 복구, 후반 추천 실패 시 기존 CSV 보존, 입력 변경 감지, CLI 도움말/실행.

skip은 **FAISS 1, PyTorch 7, Gensim 2**입니다. PyTorch 7개에는 graph projection의 loss/gradient/prediction 동등성, graph 실행 설정, 작은 실제 학습, 텍스트 unmasked mean/출력 크기 검증 등이 포함됩니다. 가짜 모델 학습 결과를 실제 backend 검증으로 계산하지 않았습니다. 실패 주입 mock은 파일 transaction 검증에만 사용합니다.

실제 대회 데이터 전체 학습, MiniLM 다운로드, GPU/실제 PyG 학습, 원본 checkpoint와 수치 동등성, 대회 점수와 실제 성능 benchmark는 미실행입니다. 설치된 모델 라이브러리가 없어서 건너뛴 테스트는 해당 환경에서 다시 실행해야 합니다.

원본 첨부 텍스트 SHA-256:

```text
3e240580bc06600814dba8de2b47beb94b1ee83cadb0c6392b2db7437cfd52cb
```

공식 참고: [Gensim Word2Vec](https://radimrehurek.com/gensim/models/word2vec.html), [Gensim SaveLoad](https://radimrehurek.com/gensim/utils.html), [PyG 2.6.1 설치](https://pytorch-geometric.readthedocs.io/en/2.6.1/install/installation.html), [PyTorch 재현성](https://docs.pytorch.org/docs/stable/notes/randomness.html), [Hugging Face Auto classes](https://huggingface.co/docs/transformers/model_doc/auto).
