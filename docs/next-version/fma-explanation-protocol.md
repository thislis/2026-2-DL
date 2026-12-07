# FMA 설명 표본과 안정성 실험

전체 데이터 학습을 시작한 시점에 [설명 정책](../../configs/fma/full-xai-policy.json)을 고정했다. 아래 명령은 전체 학습 모델과 해당 split 예측 CSV를 읽는다. 실행 결과는 `runs/fma-full-v1/xai/<split>/`에 저장한다.

## 대상과 표본

- Validation RMSE-log가 작은 T148 트리 계열을 seed 42에서 결정한다. RF와 LightGBM을 후보로 하며 동률이면 LightGBM을 사용한다. 결합 모델은 CNN–FT를 사용한다.
- Training의 `log1p(listens)` 사분위 경계로 각 평가곡의 구간을 정한다. 장르와 구간을 결합한 각 층에서 seed 42와 track ID의 SHA-256 순서로 곡을 정렬한다. 층을 순환하면서 한 곡씩 뽑아 최대 240곡을 고정한다.
- 240곡 안에서 seed 42 결합 모델의 절대 로그 오차가 가장 큰 네 곡을 선정한다. 동률은 작은 track ID 순이다. 나머지 곡의 층화 순서에서 여덟 곡을 추가한다. 두 집합에 같은 곡이 들어가지 않는다. 이 방식은 모델의 큰 실수와 장르·청취 구간의 다양성을 함께 살펴보는 용도다.
- 동일 train background와 순열을 유지한 채 모델 seed 42, 2026, 3407을 비교한다. TreeSHAP은 주 seed의 전체 설명 표본에, 다른 두 seed의 TreeSHAP과 세 seed의 결합 모델 설명은 동일한 대표곡에 계산한다. 모든 seed의 같은 곡에서 정형 SHAP, Grad-CAM, IG를 각각 비교한다.
- Validation에서는 대표 표본 중 한 곡으로 전체 실행 경로를 확인한다. Test의 수치 합 오차가 허용 범위를 벗어나거나 지도가 상수일 때 해당 곡과 실패 상태를 결과에 남긴다.

## 지도와 수치 집계

IG의 주 baseline은 무음의 전처리 결과이고 보조 baseline은 training 평균 Mel이다. 각 곡에서 64와 128 steps를 별도로 계산해 baseline과 적분 해상도 영향을 분리한다. 주 IG가 수렴하지 않으면 128, 256 steps까지 기존 수치 허용 기준으로 재계산한다. 주 seed에서 5/10/20% 가림, 각 비율의 무작위 대조 20회, head·convolution 재초기화를 수행한다.

동일 곡의 기여 벡터와 지도에서 signed Pearson 상관과 절대 기여 상위 10% 셀의 겹침률을 계산한다. 입력 Mel 지도는 유효 frame만 사용한다. 그룹 Shapley의 12개 그룹에서는 상위 한 그룹의 일치 여부다. 수렴 실패·상수·계산 예외로 정의할 수 없는 쌍은 개수와 원인을 보관한다. 층화·오차 선정 표본에서 얻은 중요도·안정성은 그 표본에 대한 요약이다.

## 실행

```powershell
.\.venv\Scripts\python -X utf8 -u scripts/fma_full_xai.py --split validation
.\.venv\Scripts\python -X utf8 -u scripts/fma_full_xai.py --split test
```

각 실행은 `predictions-<split>.csv`와 같은 데이터셋의 checkpoint를 요구한다. 중단된 계산은 같은 명령으로 다시 실행한다. 완료된 모델/곡 디렉터리는 재사용하며 checkpoint·표본 정책이 바뀌면 새 출력 경로를 지정한다. 필요하면 `--stage selection`, `tree`, `fusion`, `aggregate`로 나누어 실행할 수 있다.

| 산출물 | 내용 |
|---|---|
| `selection.json`, `population.csv`, `representatives.csv` | 선정 근거, 학습 사분위 경계, 평가곡 ID, 큰 오차·층화 대표곡 |
| `tree-s*/attributions.npz`, `*-importance.csv` | 원본 TreeSHAP, one-hot 장르 signed 합, 수치 합 대조, 표본 전체·장르별 중요도 |
| `fusion-s*/<track_id>/` | 그룹 Shapley·Grad-CAM·IG 수치 배열, 기준값·설정, 모델·PCM hash, 가림·재초기화 대조 |
| `stability-pairs.csv`, `stability-summary.csv` | 모델 seed, IG baseline, IG steps의 곡별 및 조건별 비교 |
| `deletion*.csv`, `randomization*.csv`, `diagnostics.csv` | 비교 대조군의 변경량과 상관·수치 합·수렴·0 지도 |
| `summary.json` | 완료 상태, 시도·성공·실패 건수, 유효 비교 쌍 수 |

전체 실험이 완료되면 `fma-explanation-results.md`에 대표곡과 실측 결과를 기록한다.
