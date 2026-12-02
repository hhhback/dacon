# TC v2 최종 검증 기록

검증일: 2026-12-03 (Asia/Seoul)

## 최종 결과

- `python -m unittest discover -s tests -v`: **89개 통과, 실패 0, 오류 0, 생략 0**.
- unittest 실행 시간: **51.084초**. 이 환경에서의 기록이며 대회 전체 학습 시간과 관계없습니다.
- Python 파일 27개 구문 검증 완료.
- train/evaluate/inference CLI 실행 및 README 실행 예시 14개 인자 문법 검증 완료.
- 실행 모듈의 고정 Windows/Colab 경로·노트북 magic 없음.
- 첨부 코드 추출본은 바이트 단위로 동일합니다.

## 테스트 구성

| 테스트 파일 | 개수 |
| --- | --- |
| `test_artifacts.py` | 18 |
| `test_cli.py` | 1 |
| `test_data.py` | 15 |
| `test_evaluation.py` | 7 |
| `test_features.py` | 15 |
| `test_final_cli.py` | 5 |
| `test_fold_model.py` | 6 |
| `test_models.py` | 3 |
| `test_output_names.py` | 2 |
| `test_pipeline.py` | 8 |
| `test_selection.py` | 9 |

## 핵심 검증 근거

| 영역 | 검증한 내용 |
| --- | --- |
| 원본 피처 보존 | 원본 계산 셀 실행과 열 이름·순서·값 비교. 81열 합성 입력의 133열 출력, 위치 기반 zip, epsilon, mass+mass, robust alias 검증 |
| legacy 재현 | baseline 원본 OOF 값의 동일성, FE 원본 선택 열과 OOF·최종 예측의 수치 일치. CLI 기준 FE 허용오차 1e-10, baseline 직접 예측 허용오차 1e-12 |
| 내부 fold 격리 | FeatureEngineer, 첫 scaler, 지도학습 selector, 최종 scaler가 모두 해당 fold 학습 행만 보는지 기록하여 확인 |
| 타깃 변경 불변성 | 특정 내부 검증 타깃을 크게 변경해도 해당 fold OOF 예측·행 필터가 동일. 외부 검증 타깃 변경에도 해당 외부 예측이 동일 |
| baseline 필터 | 학습 fold 최댓값만 필터링. 검증 행·외부 평가 행은 최고 타깃을 포함해 모두 유지. 상수 타깃에서 필터 해제 경로 확인 |
| 중첩 평가 | 외부 검증 ID가 내부 fit 입력에 없음. 전체 예측을 합친 MAE/NMAE, 행별 1회 평가, 내부 행·그룹 수 부족 사전 오류 확인 |
| GroupKFold | 내부·외부 그룹 집합 분리, 그룹 열의 피처 제외, 추론 CSV의 그룹 생략 지원 확인 |
| 실제 반복 실행 | 실제 LightGBM/세 앙상블을 사용한 FE를 두 새 프로세스에서 반복. 선택 결과와 예측값이 정확히 일치 |
| CLI 통합 | 두 variant의 fold-local 학습→저장→새 프로세스 추론, legacy 원본 비교, evaluate.py 평가 산출물 생성 완료 |
| 식별자·스키마 | NA/NULL/nan·앞자리 0·템플릿 순서 보존, 혼합 타입 거부, 사용자 역할 열과 출력 이름 충돌 방지 |
| 수치·실패 상태 | 비수치/NaN/inf/complex, 정수 overflow, 극단적 NMAE, 실패한 재학습 뒤 기존 모델 무효화 확인 |
| 저장·복구 | 모든 fold 전처리/모델 복구, 진단 배열 제거 및 원래 학습 객체 불변, per-fold 중요도 CSV 확인 |
| 저장 실패 | 직렬화·후속 JSON·최종 게시 실패 시 부분 폴더 미노출, 기존 파일 보존, 입력 변경 및 파일 손상/버전/구조 불일치 탐지 |

## 테스트 규모와 한계

실제 CLI 통합 검증은 합성 데이터와 2-fold·3회 FE 선택을 사용했습니다. 최종 모델의 원본 Bagging 20 / ExtraTrees 200 또는 500 / RandomForest 200 설정은 유지했습니다. 일부 누수 경계 단위 테스트는 3개의 작은 결정트리로 모델 factory만 대체하여 데이터 접근 범위를 검사합니다. 실제 LightGBM 테스트와 실제 앙상블 CLI 테스트는 별도로 통과했습니다.

배포 코드의 FE 기본값은 **fold별 1,000회 × 20개 표본 피처, 상위 100개, 내부 10-fold**입니다. 이 기본 설정으로 실제 대회 데이터 전체를 학습하지 않았습니다. 원본 CSV·과거 환경·제출값이 없어 리더보드 점수, 실제 데이터 성능 향상, 과거 실행과의 비트 단위 동일성은 검증하지 않았습니다.

Windows/PowerShell용 명령 인자와 Windows 저장 분기는 검토했지만 실제 실행 환경은 아래 Linux 환경입니다. 다른 OS·라이브러리·컴파일러·하드웨어에서 동일 결과를 보장하지 않습니다. 최대 타깃 제거가 과학적으로 타당하다는 근거도 원본 코드만으로 확인할 수 없으므로 `--keep-max-target` 비교가 가능합니다.

## 실행 환경

- Python: 3.12.16
- OS: Linux
- Architecture: x86_64

| 패키지 | 버전 |
| --- | --- |
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scipy | 1.17.0 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| lightgbm | 4.6.0 |
| threadpoolctl | 3.6.0 |

## 원본 보존

- 파일: `source_reference/dacon_TC_actual_code.txt`
- 크기: 18,925 bytes
- SHA-256: `8d00216e30543baff9cf78458bbca3fc4a21e6cd89cd765ec9954ce3cdcaf455`
- 원본 `.ipynb` 자체는 첨부되지 않았습니다. `.ipynb` 생성·변경·삭제 없이 기존 프로젝트에 합칠 수 있는 코드 묶음입니다.
- `requirements.txt`와 원본 참조 텍스트·출처 JSON은 v1의 내용을 유지합니다. Python 코드·테스트와 요청한 실행/검증 문서를 개선했습니다.
