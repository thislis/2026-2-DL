# FMA 전체 표본 모델 비교

실험 데이터는 FMA Medium에서 QA를 통과한 `fma-medium-v1` 22,433곡이다. 공식 training 18,002곡으로 전처리 통계를 계산하고 validation 2,189곡으로 설정과 checkpoint를 선택한다. 최종 비교에는 test 2,242곡을 쓴다. 목표값은 `log1p(track.listens)`다. 실행 시점의 정확한 데이터, 전처리 산출물 hash와 모든 후보 설정은 `runs/fma-full-v1/protocol.json`에 고정한다.

## 모델과 설정 선정

| 계열 | 입력 | 탐색 |
|---|---|---|
| 전체 평균 / 장르 평균 | 학습 타깃 / 장르 | 장르 평균 shrinkage 20 |
| RF | T148 + 장르 | 500 trees, 최소 leaf 표본 2/5/10 × 최대 특성 비율 0.5/1.0 |
| LightGBM | T148 + 장르 | 최대 1,000 trees, leaves 15/31/63 × 최소 child 표본 20/50, validation early stopping 50 |
| FT-style | T148 + 장르 | 기본 학습률 0.0003 × 배수 0.5/1/2, dropout 0.1/0.2 |
| CNN | log-Mel + 장르 | 기본 학습률 0.001 × 배수 0.5/1/2, dropout 0.1/0.2 |
| CNN–FT | log-Mel + T148 + 장르 | head/encoder 학습률 0.001/0.0001에 같은 배수 0.5/1/2, dropout 0.1/0.2 |
| FT-style / CNN 장르 제외 | T148 / log-Mel | 해당 계열의 선택 설정을 유지하고 장르 입력만 제거 |
| FT–CNN 예측 결합 | 두 단독 모델의 로그 예측 | 같은 seed의 FT 가중치를 0.0부터 1.0까지 0.1 간격으로 validation에서 선택 |

트리 계열은 모든 training 곡으로 후보 6개씩 비교한다. 신경망은 제한된 GPU 시간에서 같은 표본·예산으로 후보를 비교하기 위해 다음 순서를 사용한다.

1. training에서 장르 층화·seed 42로 4,096곡을 선택하고 그중 2,048곡을 같은 방식으로 뽑는다. 두 표본 모두 전체 training에서 fit한 전처리를 사용한다.
2. 각 계열의 후보 6개를 2,048곡·2 epochs로 비교한다. 전체 validation의 최저 RMSE-log 기준 상위 2개를 4,096곡·4 epochs로 다시 초기화해 비교한다. 동률이면 후보 번호가 작은 설정을 택한다.
3. 결합 모델은 선택된 FT와 CNN을 전체 training·seed 42로 학습한 결과에서 시작한다. 2 epoch 탐색에서는 한 epoch를 동결하고 한 epoch를 미세조정한다. 4 epoch 탐색과 최종 학습에서는 처음 2 epochs를 동결한다. 최종 실험에서 seed 42의 두 단독 모델을 재사용한다.
4. 설정을 `frozen.json`에 저장한 뒤 전체 training에서 각 모델을 seeds 42/2026/3407로 반복한다. 신경망은 최대 50 epochs·patience 8, AdamW, MSE-log, FT batch 128, CNN·결합 batch 16을 사용한다. 동작 환경과 pilot 근거는 [QA·pilot 결과](fma-qa-pilot-results.md)에서 확인할 수 있다.

## 실행

저장소 루트에서 전체 특성 추출을 마친 뒤 아래 순서로 실행한다. 첫 두 명령은 validation을 사용한다. test 비교는 최종 모델과 설명 표본 선정 규칙을 고정한 뒤 실행한다.

```powershell
.\.venv\Scripts\python -X utf8 -u scripts/fma_full_models.py tune --device cuda
.\.venv\Scripts\python -X utf8 -u scripts/fma_full_models.py train --device cuda
.\.venv\Scripts\python -X utf8 -u scripts/fma_full_models.py test --device cuda
```

CUDA 단일 GPU에서 모델 학습은 순차 실행한다. 중단 후 같은 명령을 실행하면 완료한 후보와 모델을 재사용한다. 신경망은 매 epoch의 validation 뒤 현재 가중치, AdamW 상태, 배치 순서와 dropout의 난수 상태, 최적 가중치와 조기 종료 기록을 임시 파일에 쓴 뒤 체크포인트를 교체한다. 같은 데이터·설정·seed·장치로 재실행하면 마지막 저장 epoch 다음부터 이어간다. 첫 저장 전이나 epoch 도중 중단되면 해당 epoch를 다시 계산한다. RF·LightGBM은 중단된 fit을 다시 실행한다.

신경망 본 학습 중의 재개 파일은 `runs/checkpoints/<run-id>.pt`, 튜닝 중에는 `runs/fma-full-v1/trials/<후보>.pt`다. 완료 결과를 게시하면 재개 파일을 정리한다. 추론용 최적 가중치는 각 run의 `model.pt`에 남고 트리는 `model.joblib`에 남는다. seed 42 결합 모델을 완료하면 `runs/fma-full-v1-fusion-s42/bundle/`에 전처리 통계·장르 사전·설명용 배경 표본까지 내보낸다. 다른 지원 모델도 저장된 run에서 `fma export`로 내보낼 수 있다.

## 산출물

- `runs/fma-full-v1/trials/`에 후보별 사용한 training 표본 hash, 표본 수, 예산과 validation RMSE-log를 저장한다. 계열별 선택은 `selected/`, 최종 설정은 `frozen.json`에 있다.
- `runs/fma-full-v1-<family>-s<seed>/`에 모델, 학습 이력, 전처리 및 예측을 저장한다. `final-runs.json`은 확정한 계열·seed별 run 목록이다.
- `runs/fma-full-v1/test/`에 seed별 전체·장르 지표, seed 간 평균·표준편차·유효 값 개수, bootstrap CI를 저장한다. RMSE-log, MAE-log, R²-log, Spearman, 보조 MAE-count를 사용한다. 상수 예측에서 정의되지 않는 Spearman 등은 결측으로 남긴다.
- 같은 test 곡과 artist 그룹을 기준으로 모델 쌍마다 1,000회 paired artist bootstrap을 적용한다. 차이는 같은 seed의 RMSE-log 차이(A−B)를 3개 seed에서 평균한 값이다. 음수이면 A의 오차가 작다.
