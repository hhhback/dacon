# DACON

DACON 대회 참가 코드 및 제출물 아카이브. 원본 데이터셋은 포함하지 않습니다 (DACON에서 재다운로드).

## 프로젝트

| 폴더 | 대회 | 내용 |
|---|---|---|
| `LG/` | LG 제품 품질 예측 | 전처리·학습·추론 파이프라인 (LightGBM/XGBoost/CatBoost) |
| `POI/` | POI 분류 | PyTorch 파이프라인 (Global Average Pooling 모델) |
| `TC/` | 테이블 분류 | 베이스라인 및 피처 엔지니어링 노트북 (CatBoost) |

### LG
`LG/pipeline/README.md`에 실행 방법이 정리되어 있습니다.

```
LG/pipeline/
├── src/           전처리·피처·모델·학습·추론 코드
├── train.sh       학습 실행
├── inference.sh   추론 실행
├── open/meta/     피처 명세 (원본 데이터의 메타데이터만)
└── output/        제출물 (clean / noise / final)
```

### POI
```
POI/
├── pipeline/      config, data_loader, model, main
├── inference.py
└── submission/    제출물
```

`pipeline/main.tfn.py`는 로컬 `tfn` 브랜치에만 있던 간소화 버전입니다 (원본: `main.py`).

### TC
```
TC/
├── basline.ipynb              베이스라인
├── Feature_Engineering.ipynb  피처 엔지니어링
├── data/                      컬럼 설명 및 제출 양식
└── submission/                제출물 10종
```

## 데이터

원본 데이터는 용량 문제로 제외했습니다. 각 대회 페이지에서 내려받아 아래 위치에 두면 코드가 그대로 동작합니다.

| 프로젝트 | 데이터 위치 | 대략 용량 |
|---|---|---|
| LG | `LG/pipeline/open/` | 32 MB |
| POI | `POI/data/` | - |
| TC | `TC/data/` | 13 MB |

`cancer`(이미지 16.6GB), `SAMSUNG`(7.4GB) 대회는 코드 없이 데이터만 있어 아카이브에서 제외했습니다.
