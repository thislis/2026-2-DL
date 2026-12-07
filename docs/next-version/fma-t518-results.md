# 공식 T518 LightGBM 보조 실험

FMA 공식 음향 통계 518개와 상위 장르로 `log1p(track.listens)`를 예측한다. 이 비교는 프로젝트가 같은 음원에서 추출한 T148의 결과와 공식 특성을 사용한 결과를 공통 평가곡에서 해석하는 데 사용한다. GUI 음원 업로드 추론에는 T148 모델을 사용한다.

## 입력과 분할

`fma-medium-v1`에서 QA를 통과한 22,433곡의 ID와 공식 `features.csv`를 결합했다. 입력 CSV의 SHA-256과 원래 3단 헤더를 QA 기록과 대조했다. 11개 특성군의 518개 수치 열이 모두 일치했고 전체 22,433곡에서 결측 대체가 필요한 특성값은 0개였다. 장르 사전에는 training에서 관찰한 16개 장르와 미상값 UNK를 담았다. 수치 입력과 장르 원핫 17열을 합친 LightGBM 입력 차원은 535다.

| 공통 분할 | 곡 수 | 역할 |
|---|---:|---|
| training | 18,002 | 수치별 중앙값·장르 사전 계산, 모델 학습 |
| validation | 2,189 | 설정 선택, seed별 부스팅 조기 종료 |
| test | 2,242 | 설정 확정 후 최종 비교 |

## 학습 조건

LightGBM 4.7.0, MSE 회귀, CPU 2스레드로 학습한다. 후보는 잎 수 15/31/63과 학습률 0.03/0.07의 여섯 조합이다. seed 42의 validation RMSE-log가 가장 낮은 조합을 선택한다. 최대 1,000회, patience 50회, 잎당 최소 20개, 행 샘플링 90%, 매 반복 열 샘플링 80%를 적용한다. training 장르의 5%를 seed별 베르누이 표집으로 UNK에 연결한다.

선정한 잎 수·학습률로 seed 42/2026/3407 결과를 저장한다. seed 42에서는 선택된 모델을 재사용하고 나머지 seed는 같은 조기 종료 규칙으로 학습한다. 전체 지표는 RMSE-log, MAE-log, R²-log, Spearman, MAE-count이며 장르별 지표에는 곡 수와 아티스트 수도 포함한다. 지표 계산은 주 모델과 동일한 함수를 사용한다.

## Validation 실측

여섯 후보 중 잎 63개, 학습률 0.07을 선택했다. 선정에 사용한 validation은 세 seed 모두 동일한 2,189곡이다.

| seed | 채택한 트리 수 | validation RMSE-log |
|---:|---:|---:|
| 42 | 52 | 0.879301 |
| 2026 | 39 | 0.880873 |
| 3407 | 58 | 0.881711 |

## 재현

저장소 루트에서 실행한다. `fit`은 산출물이 완성된 단계를 재사용한다. 입력이나 탐색 설정을 바꿀 때는 새 `--output` 경로를 지정한다. `test`는 최종 평가 때 한 번 실행한다.

```powershell
.\.venv\Scripts\python -X utf8 -u scripts/fma_t518.py fit
.\.venv\Scripts\python -X utf8 -u scripts/fma_t518.py test
```

로컬 결과는 `runs/fma-t518-official-v1/`에 저장한다.

| 산출물 | 내용 |
|---|---|
| `inputs/inputs.json` | 데이터셋·원본 해시, 실제 입력 열 이름 518개, 장르 사전, 분할 수 |
| `selection/candidates.csv`, `selection/chosen.json` | 여섯 후보의 validation 점수와 선정 설정 |
| `s<seed>/model.txt`, `s<seed>/model-config.json` | seed별 모델 및 사용한 부스팅 반복 수 |
| `s<seed>/metrics-validation.json` | seed별 validation 지표 |
| `test/metrics-all-seeds.csv` | 최종 test의 seed별 전체 지표 |
| `test/s<seed>/predictions-test.csv`, `metrics-by-genre-test.csv` | 공통 평가곡 예측과 장르별 지표 |
