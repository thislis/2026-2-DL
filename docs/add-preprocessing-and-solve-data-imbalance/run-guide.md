# 재생 수 회귀와 스테나인 예측의 장르별 처리 실험 실행

FMA의 실제 누적 재생 수 회귀와 스테나인 9등급 예측에서 이상치 제거·가중 샘플링·장르 상한을 켜고 끈 여덟 가지 조합을 비교한다. 저장소 루트에서 PowerShell로 실행한다.

```powershell
.\scripts\run-fma-imbalance.ps1
```

기본 실행은 seed 42에서 과제당 8조건으로 총 16회 학습하며, 각 학습은 50 epoch다. CUDA를 사용할 수 있으면 GPU를 사용한다. 실행기는 프로젝트의 `.venv`를 우선 사용한다. 새 환경을 설치할 때는 `uv sync --locked --python 3.11 --extra fma`를 실행한다. [전용 설정](../../configs/fma-genre-imbalance/study.toml) · [조건표와 설계 근거](implementation-plan.md)

## 데이터 준비 상태 확인

입력은 `data/processed/fma-medium-large-resplit-v2/`의 manifest, 고정 라벨 명세, T148 및 Mel 특성이다. 기존 연속 Mel 캐시는 `runs/fma-stanine-resplit-v2/mel-cache/`에서 읽는다. 버전 관리에서 제외한 데이터이므로 다른 컴퓨터에서 실행할 때도 전처리된 데이터를 준비한다.

```powershell
.\scripts\run-fma-imbalance.ps1 --prepare-only
```

이 모드는 메타데이터만 읽고 `runs/fma-genre-imbalance/cohorts/`에 두 과제가 공유하는 학습곡 목록, 제외 사유, 등급·장르별 집계를 쓴다. 세 처리는 학습곡에만 적용한다. 가중 샘플링은 학습곡의 추출 확률을 바꾸므로 아래 각 행은 과제별 두 조건에 대응한다.

| 곡 목록 | 학습 | 검증 | 테스트 |
|---|---:|---:|---:|
| 처리 전 | 29,560 | 3,595 | 2,242 |
| 이상치 제거 | 29,125 | 3,595 | 2,242 |
| 장르별 상한 | 20,251 | 3,595 | 2,242 |
| 이상치 제거 후 상한 | 20,131 | 3,595 | 2,242 |

학습 장르당 상한은 원본 학습 29,560곡의 10%인 2,956곡이다. 이상치 제거만 적용하면 학습에서 435곡이 제외되며 이 중 238곡이 실제 9등급이다. 9등급에 미치는 영향은 전체 테스트의 9등급 재현율로 확인할 수 있다.

모든 조건에서 epoch당 29,560회를 복원 추출하고, 같은 seed와 조건의 두 과제는 곡 추출 순서를 공유한다. 각 과제·조건은 seed별 공통 CNN·FT 초기 가중치에서 시작해 자체 출력층과 인코더를 독립적으로 학습한다. 정규화에는 해당 조건의 고유 학습곡과 유효 Mel 프레임만 쓰며, 검증·테스트에는 이 학습 통계를 적용한다.

## 중단 후 재개와 결과 확인

같은 설정으로 명령을 다시 실행하면 완료 조건을 재사용하고, 진행 중이던 조건을 마지막 완료 epoch부터 이어간다. 데이터와 설정이 일치하는 기존 스테나인 전용 실행의 완료 조건도 재사용할 수 있다. 설정·seed 구성을 변경한 실험은 별도 출력 경로를 지정한다. 아래 명령은 두 과제의 8조건을 세 seed로 반복해 총 48회 학습한다.

```powershell
.\scripts\run-fma-imbalance.ps1 --seeds 42 2026 3407 --output runs/fma-genre-imbalance-3seeds
```

기본 결과 폴더는 `runs/fma-genre-imbalance/`다.

| 결과 | 확인할 내용 |
|---|---|
| `comparison.html` | 동일 검증·테스트곡에서 과제별 8조건의 성능과 방법별 효과 |
| `metrics.csv`, `metrics-by-genre.csv` | 스테나인 전체·장르별 오차, 실제 9등급 곡 수와 재현율 |
| `factorial-effects.csv`, `factorial-pairs.csv` | 스테나인 테스트의 방법별 장르 평균 등급 MAE 개선량과 네 쌍의 개별 차이 |
| `listens-metrics.csv`, `listens-metrics-by-genre.csv` | 회귀의 전체·장르별 RMSE-log, WAPE, 재생 수 MAE와 평균 부호 오차 |
| `listens-factorial-effects.csv`, `listens-factorial-pairs.csv` | 회귀 테스트의 방법별 RMSE-log 개선량과 네 쌍의 개별 차이 |
| `cohorts/`, `normalization/` | 분할별 곡 목록·제외 사유·학습곡으로 추정한 통계 |
| `seed-42/condition-01/` 등 | 스테나인 조건별 체크포인트·학습 이력·학습 노출·곡별 예측 |
| `seed-42/listens/condition-01/` 등 | 회귀 조건별 체크포인트·학습 이력·학습 노출·곡별 예측 |

검증 3,595곡에서 스테나인은 장르 평균 등급 MAE(`genre_macro_mae`), 회귀는 원래 로그 출력의 RMSE-log로 체크포인트를 선택한다. 두 과제의 모든 체크포인트를 확정한 뒤 고정 Medium 테스트 2,242곡 전체를 평가한다. 회귀의 재생 수 지표에는 `max(0, expm1(로그 출력))`으로 변환한 실수 예측을 사용한다. 방법별 개선량은 같은 seed에서 다른 두 방법을 고정한 네 쌍의 `주지표(끔) − 주지표(켬)`을 평균한 값이다. 양수면 해당 과제의 주지표 오차가 줄었다는 뜻이다.
