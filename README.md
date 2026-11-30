# DACON 대회 코드 아카이브

제품 품질 예측, 관광지 분류와 테이블 분류 대회의 코드·노트북·제출 파일을 보관합니다.

## 프로젝트

| 폴더 | 공개 코드 | 검토할 지점 |
|---|---|---|
| LG/pipeline/ | 전처리·피처 생성·학습·추론 | 데이터 흐름과 교차 검증 기반 스태킹 |
| POI/ | 이미지·텍스트를 사용하는 관광지 분류 | 데이터 로더, 모델과 학습 루프 |
| TC/ | 테이블 분류 노트북 | 피처 엔지니어링과 모델 비교 |

## 코드 읽기 순서

### LG 제품 품질 예측

1. LG/pipeline/src/preprocess.py — 입력 전처리
2. LG/pipeline/src/feature.py — 피처 처리
3. LG/pipeline/src/model.py — 교차 검증과 스태킹
4. LG/pipeline/src/train.py — 학습
5. LG/pipeline/src/inference.py — 저장된 모델 추론

[당시 실행 환경과 명령](LG/pipeline/README.md)을 함께 참고하세요. train.sh에는 기존 model 디렉터리 삭제가 포함되어 있어 재학습 동작을 확인한 뒤 실행해야 합니다.

### POI 분류

POI/pipeline/config.py, data_loader.py, model.py, main.py에서 설정부터 학습까지 읽을 수 있습니다. run.sh는 Linux 환경의 readlink 명령을 사용합니다.

### 테이블 분류

TC/basline.ipynb와 TC/Feature_Engineering.ipynb에 베이스라인과 피처 엔지니어링 과정이 있습니다. notebooks의 저장된 출력은 과거 실행 기록이며 이번 검토에서 다시 실행한 결과가 아닙니다.

## 재현 조건

원본 데이터와 학습된 모델은 포함하지 않았습니다. 각 대회의 데이터와 당시의 의존성 환경을 별도로 준비해야 합니다. requirements의 일부 버전은 오래된 환경을 전제로 하므로 현재 Python에서 설치가 보장되지 않습니다.

제출 CSV는 당시 산출물입니다. CSV 파일만으로 리더보드 점수나 순위를 입증할 수 없으며 이 저장소에서 확인되지 않은 성과를 기재하지 않습니다.

## 검증 범위

2026-11-30에 Python 파일의 구문과 파일 구성을 확인했습니다. 데이터가 필요한 전처리·학습·추론, GPU 실행과 노트북 전체 재실행은 수행하지 않았습니다.
