# DACON speaker — 리뷰 반영 최종 개선판 v2

`preprocessing_data.ipynb`에서 추출한 실제 코드를 모듈화한 버전의 후속 개선판입니다.
**기본 분할을 Dialogue_ID 그룹 분할로 바꾸고, 학습 직전에 대화 중복을 다시 검증합니다.**
문장 결합·공백 처리·토크나이징·평균 풀링·유효한 학습 설정은 유지했습니다.
분할과 입력 검증을 강화했으므로 기존 행 분할 점수와 같은 조건의 결과는 아닙니다.

## 1. 적용 범위와 이전 버전에서 이동하기

원본에는 실제 학습 호출(Cell 17), 검증(Cell 18), 추론·제출 저장(Cell 26–27)이 있습니다.
`preprocess.py`, `train.py`, `inference.py`는 그 흐름을 분리한 것입니다.
이번 수정 대상은 Python 구현·테스트와 README이며, 원본 TXT와 의존성 파일은 변경하지 않았습니다.

첨부는 `.ipynb` 자체가 아닌 코드 추출 TXT입니다. 원본 노트북 JSON·출력·메타데이터는 제공되지 않았습니다.
ZIP은 기존 `speaker/`에 추가·교체할 파일이며 `.ipynb`를 생성·수정·삭제하는 항목은 없습니다.
기존 저장소의 노트북을 유지하세요. 첨부 TXT는 `original/`에 바이트 그대로 보관했고,
`original/SOURCE_MANIFEST.json`에 SHA-256과 셀 범위를 기록했습니다.

**v2는 artifact schema 2를 사용합니다.** v1의 전처리 결과와 체크포인트는 그대로 읽지 않습니다.
새 출력 디렉터리에서 전처리와 학습을 다시 실행하세요. JSON의 버전 숫자만 바꾸거나 서로 다른
실행 결과의 가중치·라벨 파일을 섞으면 일관성을 보장할 수 없습니다.

## 2. 시니어 ML 리뷰: 발견 사항과 반영 내용

| 중요도 | 발견한 문제 | 반영한 변경 |
| --- | --- | --- |
| 높음 | 행 분할에서 같은 대화가 양쪽에 포함되고 Dialogue_ID도 입력에 사용됨 | 그룹 분할 기본값, overlap=0 감사; ID 텍스트 제외 옵션 추가 |
| 높음 | 전처리 후 CSV·라벨 매핑이 바뀌어도 학습에 들어갈 수 있음 | 파일 SHA-256, 원본 행 위치, 클래스 매핑, 그룹 분리를 학습 전에 재검증 |
| 높음 | 길이만 같은 제출 파일이 다른 순서일 수 있음 | 기본적으로 양쪽 ID와 순서 일치 요구; 위치 대응은 명시적 옵션 |
| 높음 | 실패 중 남은 체크포인트가 완성본처럼 사용될 수 있음 | 최고 가중치 복원·재검증까지 성공한 뒤 최종 manifest 생성; 미완료본 추론 거부 |
| 중간 | split seed만으로 학습 재현성을 보장할 수 없음 | 엄격 결정성 기본값, worker seed, train/validation별 RNG 분리, 환경 기록 |
| 중간 | 중복 CSV 헤더, 폭이 다른 행, 빈/중복 ID, 혼합 라벨 타입 | pandas 읽기 전 구조 검사, 명확한 입력 오류, 클래스 타입·정렬 검증 |
| 중간 | 새 CSV 검사기가 긴 발화를 기본 약 128 KiB 필드 제한으로 거부 | 플랫폼에 맞게 제한을 높여 읽고 복원; 140,000자 발화 회귀 테스트 통과 |
| 중간 | 전처리 저장 실패와 출력 경로 중첩 | 임시 디렉터리에서 완성 후 게시; 기존 출력·입력 디렉터리 안 쓰기 거부 |
| 유지한 수정 | 원문의 Linear(1024), pooling 반환, best model=None 가능성 | 실제 hidden_size, 기본 logits 반환, 첫 epoch 저장; 비교 모드는 명시적으로 유지 |

`Dialogue_ID` 그룹 분리는 해당 ID가 공유되는 누수를 막습니다. 다른 ID로 중복 등록된 대화,
동일 화자의 다른 대화, 수집 시점 차이까지 분리한 평가는 아닙니다. 평가 목표가 미관측 화자나
미래 시점이라면 그 기준에 맞는 별도 분할 설계가 필요합니다.

## 3. 파일 구성

| 경로 | 역할 |
| --- | --- |
| `preprocess.py`, `train.py`, `inference.py` | 전처리·학습·제출 생성 CLI |
| `src/preprocessing.py` | 원문 텍스트·라벨 처리, 원문 비교용 행 분할 |
| `src/splitting.py` | 그룹 분할, 후보 선택, 행·그룹·클래스 감사 |
| `src/artifacts.py` | schema 2, 파일 무결성, 전처리 결과 일관성 검증 |
| `src/submission.py` | ID 정렬 확인, 예측 라벨 역변환, Target 교체 |
| `src/datasets.py`, `src/model.py`, `src/engine.py` | Dataset, 평균 풀링 분류기, 학습·검증·추론 |
| `src/checkpoint.py` | 완성된 체크포인트 확인, 로컬 설정·가중치 복원 |
| `src/config.py`, `src/utils.py`, `src/io_utils.py` | 기본값, 결정성, 엄격 입출력과 저장 |
| `tests/`, `VALIDATION.json` | 회귀 테스트와 실제 검증 기록 |
| `requirements*.txt`, `original/` | 이전 버전 그대로인 의존성 선언과 원본 자료 |

## 4. 실행 예시

Python 3.10 이상, 프로젝트 루트 `speaker/`에서 실행합니다.
아래 `data/`, `artifacts/`, `outputs/`는 예시 경로이며 CLI로 자유롭게 지정할 수 있습니다.
여러 줄 bash 명령은 Windows에서는 한 줄로 합쳐 실행할 수 있습니다.

```bash
cd speaker
python -m venv .venv
```

macOS/Linux는 `source .venv/bin/activate`, Windows PowerShell은
`.\.venv\Scripts\Activate.ps1`로 활성화한 뒤 설치합니다.

```bash
python -m pip install -r requirements.txt
```

### 4.1 기본 그룹 분할 → 학습 → 추론

```bash
python preprocess.py \
  --train-csv ./data/raw/train.csv \
  --test-csv ./data/raw/test.csv \
  --output-dir ./data/processed_v2 \
  --split-strategy group \
  --validation-size 0.1 \
  --split-candidates 128 \
  --seed 1011

python train.py \
  --data-dir ./data/processed_v2 \
  --output-dir ./artifacts/speaker_v2_run01 \
  --device auto \
  --epochs 8 \
  --batch-size 64 \
  --max-length 200 \
  --learning-rate 0.00002

python inference.py \
  --checkpoint-dir ./artifacts/speaker_v2_run01 \
  --test-csv ./data/raw/test.csv \
  --sample-submission ./data/raw/sample_submission.csv \
  --output-csv ./outputs/submit_v2.csv \
  --device auto
```

첫 전처리는 tokenizer를 조회할 수 있고, 학습은 pretrained 가중치를 내려받을 수 있습니다.
`--test-csv`는 전처리에서 생략할 수 있습니다. 그런 경우 추론에서 원시 test를 지정합니다.
이미 전처리한 test를 사용하려면 추론의 `--test-csv` 대신 `--data-dir ./data/processed_v2`를 사용합니다.
두 입력 옵션은 동시에 지정할 수 없습니다.

### 4.2 모델 다운로드 없이 텍스트 전처리만

```bash
python -m pip install -r requirements-preprocess.txt
python preprocess.py \
  --train-csv ./data/raw/train.csv \
  --test-csv ./data/raw/test.csv \
  --output-dir ./data/processed_v2_offline \
  --sep-token "</s>" \
  --split-strategy group \
  --validation-size 0.1 \
  --split-candidates 128 \
  --seed 1011
```

이는 텍스트 결합·라벨 인코딩·분할만 실행합니다. 토큰 ID 생성이나 모델 학습은 실행하지 않습니다.
원문 최종 모델의 separator가 `</s>`인 근거는
[모델 tokenizer_config.json](https://huggingface.co/j-hartmann/emotion-english-distilroberta-base/blob/main/tokenizer_config.json)입니다.
학습에서 실제 tokenizer separator와 저장값이 같은지 다시 확인합니다.

### 4.3 원문의 행 분할과 비교하기

```bash
python preprocess.py \
  --train-csv ./data/raw/train.csv \
  --output-dir ./data/processed_v2_legacy_row \
  --sep-token "</s>" \
  --split-strategy row \
  --validation-size 0.1 \
  --seed 1011
```

`row`는 원문의 LabelEncoder + stratified `train_test_split` 멤버십과 반환 순서를 유지합니다.
실제로 겹친 Dialogue_ID 수를 출력하고 `split_report.json`에 기록합니다.
원문 비교용 옵션이며, 대화가 완전히 분리된 평가로 표시하지 않습니다. 그룹 분할 실패 시 이 모드로 자동 전환하지 않습니다.

### 4.4 Dialogue_ID를 입력 문장에서 제외하기

```bash
python preprocess.py \
  --train-csv ./data/raw/train.csv \
  --test-csv ./data/raw/test.csv \
  --output-dir ./data/processed_v2_no_dialogue_feature \
  --sep-token "</s>" \
  --exclude-dialogue-id

python train.py \
  --data-dir ./data/processed_v2_no_dialogue_feature \
  --output-dir ./artifacts/speaker_v2_no_dialogue_feature \
  --device cpu
```

그룹 분리에는 여전히 Dialogue_ID를 사용하며, 문장에서는 마지막 separator와 ID만 제외합니다.
추론은 체크포인트의 `include_dialogue_id` 설정을 자동 적용하므로 같은 옵션을 다시 입력하지 않습니다.
이 옵션은 원문 텍스트를 바꾸는 명시적 비교 실험입니다. 기본값은 원문처럼 ID를 포함합니다.

### 4.5 ID가 없는 제출 양식, 장치와 결정성

기본 추론은 test와 sample 양쪽에 ID가 있어야 합니다. ID가 없고 행 순서가 같음을 확인한 경우에만
기존 추론 명령에 `--allow-positional-submission`을 추가하세요. **양쪽 ID가 있는데 순서가 다르면
이 옵션으로도 통과하지 않습니다.** sample에는 `Target` 컬럼이 필수입니다.

`--device cpu`는 CPU, `--device cuda`는 CUDA를 명시적으로 선택합니다.
`auto`는 CUDA 사용 가능 여부로 선택하며, `cuda`를 요청했는데 없으면 오류를 냅니다.
메모리가 부족하면 `--batch-size`를 줄이세요. `--num-workers` 기본값은 0입니다.

학습·추론은 엄격 결정성이 기본입니다. 지원되지 않는 연산 때문에 중단되고 해당 차이를 받아들일 경우에만
`--allow-nondeterministic`을 명시하세요. seed 자체는 이 옵션을 사용해도 설정합니다.
`CUDA_VISIBLE_DEVICES`나 특정 GPU 번호를 코드에서 강제로 지정하지 않습니다.

## 5. 그룹 분할의 정확한 의미

`--validation-size 0.1`은 고유 대화 그룹의 10%를 의미하며 그룹 개수는 올림합니다.
대화별 행 수가 다르면 검증 행 비율은 10%와 다릅니다.
이는 [sklearn GroupShuffleSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html)의 그룹 단위 동작입니다.
`split_report.json`에서 실제 행·그룹 비율, 클래스별 행·그룹 수를 확인하세요.

후보는 seed가 고정된 `GroupShuffleSplit`로 생성합니다. 기본 후보 수는 128, 허용 범위는 1–10,000입니다.
모든 클래스가 학습·검증 양쪽에 존재하는 후보만 다음 점수로 평가합니다.

```text
행 비율 오차 + 0.5 × (학습 클래스 분포 TV + 검증 클래스 분포 TV)
TV = 0.5 × sum(abs(해당 분할의 클래스 비율 - 전체 train의 클래스 비율))
```

점수가 같으면 행 비율 오차 → 검증 TV → 학습 TV → 먼저 생성한 후보 순서로 선택합니다.
모델의 예측값이나 검증 점수로 유리한 분할을 고르지 않습니다.
선택한 그룹 분할 내부의 행은 원본의 상대적 순서를 유지합니다.

한 클래스가 한 대화에만 있으면 클래스 완전성과 그룹 분리를 동시에 만족할 수 없어 중단합니다.
빈 ID, 대화 한 개, 빈 분할, 잘못된 분할 비율도 명확히 실패합니다.
제한된 후보 안에서 적절한 분할을 못 찾았다는 오류는 모든 조합에서 불가능하다는 뜻이 아닙니다.
이 경우 후보 수·검증 비율을 조정하거나 독립된 대화를 추가해야 하며, 행 분할로 자동 완화하지 않습니다.

## 6. 입력 검증과 원문에서 유지한 계산

| 입력 | v2 처리 |
| --- | --- |
| `Utterance`, `Speaker` | train/test 필수 문자열; 결측·비문자열을 조용히 채우지 않음 |
| `Dialogue_ID` | train/test 필수; 결측·빈/공백 ID·비유한 숫자 거부, 문자열 변환 후 그룹화 |
| `Target` | train 필수, 최소 2클래스; 문자열/불리언/숫자 혼합 및 비유한 값 거부 |
| `ID` | 있으면 빈 값·중복 거부; 제출 정렬 검증에서는 양쪽 ID가 기본 요구사항 |
| CSV/JSON | 중복/빈 헤더·행 폭 불일치, 중복 JSON 키·NaN/Infinity 거부 |

원시 CSV의 pandas 타입 추론은 유지합니다. 숫자로 읽힌 Dialogue_ID는 선행 0이 없어질 수 있습니다.
그룹 문자열을 임의로 strip하거나 소문자로 바꾸지 않으므로 서로 다른 표기의 동일 대화는 입력에서 정리해야 합니다.
제출용 ID는 별도 문자열로 읽어 선행 0과 리터럴 `NA`를 유지합니다.
원시 입력은 기본 `utf-8-sig`, 전처리 결과는 UTF-8입니다. 원시 CSV가 CP949이면 전처리/추론에
`--encoding cp949`를 사용하세요. 학습은 저장된 UTF-8 전처리 파일을 읽습니다.

| 계산 | 유지한 값·동작 |
| --- | --- |
| 텍스트 | Utterance + separator + Speaker + separator + 문자열 Dialogue_ID; 제외 옵션 시 마지막 부분만 생략 |
| 공백 | `.replace("  ", " ").replace("   ", " ")` 각 1회; 탭·개행·중복 행 유지 |
| 라벨 | 전체 train의 LabelEncoder 정렬 순서를 저장; 양쪽 클래스 포함 확인 |
| Backbone | `j-hartmann/emotion-english-distilroberta-base` |
| 토큰 | special tokens=True, padding=max_length, truncation=True, token_type_ids/attention_mask=True |
| 길이/배치/epoch | 200 / 64 / 8 |
| Pooling | 마지막 hidden state의 token 평균, padding 위치 포함 |
| 학습 | AdamW lr=2e-5, betas=(0.9, 0.999), eps=1e-6, weight_decay=0.1; CE loss |
| 평가·선택 | micro-F1, 배치 loss 단순평균, 첫 epoch 저장 후 엄격한 점수 개선 시 갱신 |
| 비활성 설정 | scheduler=None, 실제 label smoothing=0; 원문의 미사용 옵션을 새 기능으로 연결하지 않음 |

v1의 오류 수정도 유지합니다. 분류기 입력은 config.hidden_size, 기본 forward는 logits를 반환하며,
길이 1 토큰 축이 사라지지 않도록 배치 축만 squeeze합니다.
`--model-output notebook-pooling`은 원문의 pooling 반환을 비교하는 용도입니다.
hidden dimension을 클래스처럼 취급하므로 라벨 범위 초과 예측은 거부하며, 원본 전체의 완전 재현은 아닙니다.

## 7. 저장 결과, 무결성, 재현성

| 결과 | 주요 파일 |
| --- | --- |
| 전처리 데이터 | `train_full.csv`, `train.csv`, `validation.csv`, 선택적 `test.csv` |
| 분할 근거 | `split_indices.json`, `group_ids.json`, `split_report.json` |
| 전처리 설정 | `labels.json`, `preprocessing.json`, `preprocessing_report.json`, 선택적 `test_rows.json` |
| 체크포인트 | `model_state.pt`, `backbone/config.json`, `tokenizer/`, 라벨·전처리 설정 사본 |
| 학습 근거 | `training_config.json`, `data_provenance.json`, `best_checkpoint.json`, `history.json`, `metrics.json` |
| 완료·무결성 | 각 결과 디렉터리의 `artifact_manifest.json` |

학습은 모델 로딩 전에 manifest의 파일 목록·크기·SHA-256을 확인합니다.
이후 `train_full.csv`와 기록된 원본 행 위치로 분할 CSV를 대조하고, 클래스 매핑·그룹 분리를 다시 감사합니다.
전처리는 임시 디렉터리에서 모든 저장과 검증이 성공한 뒤 최종 경로로 옮깁니다.
학습 완료 manifest는 최고 가중치 복원과 검증까지 성공한 뒤에만 기록합니다.
실패한 학습의 일부 파일은 남을 수 있지만 완성 manifest가 없는 체크포인트는 외부 추론에 사용하지 못합니다.
해시는 우발적인 혼합·손상 검출용이며 출처를 보증하는 전자서명은 아닙니다.

출력은 새 파일 또는 새/빈 디렉터리만 허용합니다. 입력 artifact 디렉터리 내부나 기존 결과를 덮어쓰지 않습니다.
제출 CSV는 완전히 쓴 임시 파일을 기존 파일과 충돌하지 않게 게시합니다.
매 실행마다 `run02`, `submit_v2_run02.csv`처럼 새 경로를 사용하세요.

추론은 저장한 config와 tokenizer만 로컬에서 읽고 state dict를 `weights_only=True`, strict matching으로 복원합니다.
체크포인트 디렉터리를 통째로 보관해야 합니다. optimizer resume 기능은 추가하지 않았습니다.

Python/NumPy/torch/CUDA seed, worker seed를 설정하고 train/validation/inference RNG를 분리했습니다.
엄격 결정성에서는 cuBLAS workspace와 PyTorch deterministic algorithms도 설정하며, 지원되지 않으면 오류를 냅니다.
사용자 지정 `CUBLAS_WORKSPACE_CONFIG`가 충돌하거나 CUDA가 먼저 초기화된 경우에는 안내에 따라 새 프로세스에서 실행합니다.
단, 하드웨어·패키지 버전이 달라져도 비트 단위 결과가 같다는 보장은 아닙니다.
근거: [PyTorch 재현성 문서](https://docs.pytorch.org/docs/stable/notes/randomness.html).

전처리에 입력 SHA-256·패키지 버전을, 학습에 Python/PyTorch/CUDA/cuDNN·설정·가능한 모델 commit을 기록합니다.
원격 모델은 실제 커밋 해시를 `--revision`에 지정하면 고정할 수 있습니다. 모델 ID를 바꾸면 다른 저장소의
기존 revision은 자동 상속하지 않습니다. 로컬 파일은 `--pretrained-model`, 캐시는 `--cache-dir`,
캐시만 사용하려면 `--local-files-only`를 사용하세요. 의존성 선언은 lockfile이 아니므로 버전 기록도 함께 보관하세요.

## 8. 테스트와 검증 한계

```bash
python -m unittest discover -s tests -v
python -m compileall -q src preprocess.py train.py inference.py tests
```

실제 검증 결과: **총 77개 중 63개 통과, 14개 명시적 skip**

검증 환경: Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0. PyTorch/Transformers 미설치.

테스트는 원문 공백·라벨·행 분할 회귀, 그룹 중복 0, 클래스 편중·희귀 대화·불균등 그룹,
분할 재현성, 변조된 분할/manifest/체크포인트, 제출 ID·길이·라벨 검증, 저장 실패와 경로 보호,
오프라인 CLI 및 소형 모델의 shape·pooling·best 선택을 다룹니다.

현재 환경에서 PyTorch/Transformers가 없는 모델 테스트는 명시적으로 skip합니다.
실제 Hugging Face 가중치 다운로드, 대회 데이터 전체 학습, 실제 가중치 저장/복원·추론,
CUDA 결정성은 실행했다고 주장하지 않습니다. skip은 통과가 아닙니다.
그룹 분할 점수는 원문의 행 분할 점수와 직접 같은 지표 조건으로 비교할 수 없으며 성능 향상을 보장하지 않습니다.
