# 관광지 이미지·텍스트 분류

DACON 관광 데이터 AI 경진대회(2022) 코드입니다. 관광지 사진과 설명 텍스트로 카테고리를 분류하는 멀티모달 모델을 TensorFlow·PyTorch로 실험했습니다.

## 구성

| 경로 | 내용 | 구분 |
|---|---|---|
| pipeline/ | 설정(config) · 데이터 로더 · 이미지(InceptionV3)+텍스트(RoBERTa) 결합 모델 · 학습 루프(main) | 직접 구현 |
| notebooks/01_preprocess_text, Text_augmentation | 텍스트 정제, 띄어쓰기 보정, 데이터 증강 | 직접 구현 |
| notebooks/02_modeling, MLM, mlm_final, torch | 멀티모달 학습, 도메인 MLM 추가 학습, PyTorch 계층 분류 | 직접 구현 |
| notebooks/Baseline, kelip, Hierarchal_Classification_Networks | 베이스라인, KELIP 제로샷, 계층 분류 실험 | 직접 구현 |
| notebooks/experiments/ | 위 노트북들의 이전 버전 | 직접 구현 |
| notebooks/pretraining/ | 한국어 BERT 사전학습, KcELECTRA NSMC, TF MLM 미세조정 | 공개 튜토리얼 실습 |

읽는 순서: pipeline/config.py → data_loader.py → model.py → main.py, 노트북은 01_preprocess_text → 02_modeling → mlm_final.

## 실행 조건

Google Colab에서 작성했고 대부분 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 원본 데이터와 학습된 모델은 포함하지 않았습니다. API 키·토큰은 `<REDACTED>`로 바꿨습니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다. 리더보드 점수·순위는 이 저장소에서 확인되지 않아 기재하지 않습니다.
