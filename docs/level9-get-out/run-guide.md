# FMA 9등급 제외·재생 수 분포 조정 실험 실행

시드 42에서 **기준선, 9등급 제외, 평균·중앙값 조정**을 각각 Experimental 학습곡 사용·미사용으로 비교한다. 여섯 조건을 인기 등급 예측과 누적 재생 수 회귀에 적용해 총 12개 모델을 학습한다. [조건별 곡 수와 비교 기준](implementation-plan.md) · [실험 설정](../../configs/level9-get-out/study.toml)

## 학습 데이터 준비

저장소 루트에서 PowerShell로 실행한다. 새 Python 환경에서는 `uv sync --locked --python 3.11 --extra fma`로 의존성을 설치한다. 실험에는 로컬에 전처리한 `data/processed/fma-medium-large-resplit-v2/`의 manifest, 고정 등급 명세, T148 음향 통계와 log-Mel 특성이 필요하다. 기본 설정은 기존 연속 Mel 캐시 `runs/fma-stanine-resplit-v2/mel-cache/`를 사용한다.

```powershell
.\scripts\run-fma-level9.ps1 --prepare-only
```

준비 명령은 `runs/level9-get-out/cohorts/`에 조건별 학습곡 ID와 해시, 학습 분포, 공통 검증·테스트 ID를 기록하고 종료한다. 현재 데이터에서 확인된 고유 학습곡 수는 다음과 같다.

| 학습곡 구성 | Experimental 사용 | Experimental 미사용 |
|---|---:|---:|
| 기준선 | 29,560 | 21,167 |
| 9등급 제외 | 28,712 | 20,340 |
| 평균·중앙값 조정 | 15,374 | 11,041 |

평균·중앙값 조정 후 두 값의 상대 차이는 각각 **4.995%**, **4.997%**다. `cohorts/summary.csv`의 `relative_gap`은 비율로 기록한다. 다른 데이터에서 조건을 구성할 수 없으면 해당 행의 `status`와 `reason`에 사유를 남기고 준비된 조건으로 진행한다.

## 학습 시작과 재개

```powershell
.\scripts\run-fma-level9.ps1
```

기본 장치는 CUDA가 있는 경우 GPU, 그 외에는 CPU다. 매 epoch 전체 검증 3,595곡에서 등급 모델은 장르 평균 등급 MAE, 회귀 모델은 RMSE-log를 측정한다. 두 모델 모두 최대 50 epoch까지 학습하며, 검증 오차가 기준값보다 0.001 초과 낮아지지 않은 상태가 연속 7회가 되면 조기 종료한다. 테스트에는 종료 전 가장 낮은 검증 오차를 기록한 가중치를 사용한다.

중단 후 같은 명령을 실행하면 마지막 완료 epoch의 모델·옵티마이저·난수 상태와 조기 종료 대기 횟수를 복원한다. 완료한 모델과 검증된 예측 파일은 재사용한다. 설정을 바꿔 별도 실험을 실행할 때는 `--config <TOML 경로> --output <새 결과 폴더>`를 지정한다.

## 결과 확인

기본 결과 폴더는 `runs/level9-get-out/`이다. 모든 모델의 검증 선택을 `selection.json`에 기록한 뒤 동일한 테스트 2,242곡을 평가한다.

| 파일 | 확인할 내용 |
|---|---|
| `cohorts/cohorts.json`, `cohorts/evaluation-ids.json`, `cohorts/summary.csv` | 학습곡 ID·해시, 장르·등급별 곡 수, 재생 수 분포, 공통 평가곡 ID |
| `comparison.html`, `comparisons.csv` | 전체·1~8등급·9등급·Experimental·그 외 장르에서 기준선 대비 차이와 Experimental 미사용 오차에서 사용 오차를 뺀 값 |
| `stanine-metrics.csv`, `listens-metrics.csv` | 다섯 평가 집합의 곡 수와 과제별 오차, 실제 9등급 재현율 또는 재생 수의 평균 부호 오차 |
| `stanine-by-grade.csv`, `listens-by-grade.csv`, `listens-high-counts.csv` | 실제 등급별 절대오차와 전체 오차 기여율, 4,695회·9,272회 이상 곡의 과소예측 |
| `training-costs.csv` | 선택·종료 epoch, 종료 사유, 업데이트 수, 완료한 epoch의 학습·검증 시간 합계(초) |
| `seed-42/<stanine 또는 listens>/condition-01/` 등 | 조건별 `recent.pt`, `best.pt`, 학습 이력, 곡 노출 집계, 검증·테스트 곡별 `predictions.csv` |

Experimental 미사용 조건도 테스트의 Experimental 176곡 전체를 평가한다. 모델 입력에서는 미학습 장르를 `UNK`로 변환하고, 결과표에서는 manifest의 원래 장르로 집계한다. 등급별 절대오차 기여율의 분모는 각 모델의 전체 테스트 절대오차 합이다.
