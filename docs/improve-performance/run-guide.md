# 재생 수 예측 개선 버전 실행 가이드

## 예측 범위 GUI

저장소 루트에서 실행한다. GUI는 저장소에 포함된 seed 42 결합 모델을 불러온다. 업로드 추론에는 별도 FMA 원본 다운로드가 필요하지 않다.

```powershell
uv sync --locked --python 3.11 --extra fma --extra gui
uv run streamlit run apps/fma_gui.py --server.address 127.0.0.1 -- --config configs/improve-performance/gui.toml
```

터미널의 로컬 주소를 열고 **내 음원 업로드**에서 29초 이상인 MP3·WAV·FLAC 파일을 선택한다. 장르를 알고 있으면 입력하고, 알 수 없으면 **모름**으로 둔다. 곡의 점추정과 재생 수 범위를 함께 읽고, 모델이 주목한 구간을 재생해 본다. 목표 포함률은 여러 곡에 대한 목표다. 실제 인기 상위곡에서의 포함률과 범위 폭은 [결과 요약](results.md)에서 확인한다.

## 실험 재현

아래 명령은 공식 FMA Medium 원본, `data/processed/fma-medium-v1`의 T148·Mel 캐시와 [이전 버전 전체 학습](../next-version/fma-full-model-protocol.md)을 전제로 한다. 손실 실험에는 `runs/fma-full-v1/selected/fusion.json`과 seed별 FT·CNN 원본 run이 필요하다. 모델 번들만 받은 환경에서는 위 GUI부터 사용할 수 있다.

| 작업 | 루트에서 실행할 명령 |
|---|---|
| 고정 인코더 손실 비교 · 3개 seed | `uv run python scripts/fma_loss_comparison.py --mode frozen --device cuda` |
| 아티스트 이력 비교 · CPU | `uv run python scripts/fma_artist_history.py` |
| 배포 모델의 구간 재보정 | `uv run python scripts/fma_calibrate_intervals.py --device cpu --output runs/improve-performance/intervals-reproduced.json` |

손실 비교의 seed별 가중치·이력·예측·지표는 `runs/fma-performance-v2-loss/`에 저장한다. 완료된 조건은 같은 명령을 다시 실행하면 재사용한다. 아티스트 이력 실험에 관측 시각이 있는 과거 청취 기록을 추가하거나 출력 폴더를 지정하는 방법은 [이력 실험](artist-history.md)에 있다.

### 새 손실 후보로 직접 추론하기

고정 인코더 실험을 완료한 뒤 아래 순서로 실행한다. 첫 명령은 독립 FT·CNN 가중치와 새로 학습한 헤드를 하나의 추론 번들로 조립한다. 두 번째 명령은 바로 그 후보의 검증용 범위를 생성한다. 기본 경로는 seed 42의 횟수 MAE 후보이며, 이미 내보낸 번들은 그대로 사용할 수 있다.

```powershell
uv run python scripts/fma_export_frozen.py
uv run python scripts/fma_calibrate_intervals.py --bundle runs/fma-performance-v2-loss/s42-count_mae/bundle --output runs/fma-performance-v2-loss/s42-count_mae/intervals.json --device cuda
uv run streamlit run apps/fma_gui.py --server.address 127.0.0.1 -- --config configs/improve-performance/gui-candidate.toml
```

CPU 환경에서는 각 실험 명령의 `--device cuda`를 `--device cpu`로 바꾼다. [배포 모델 설정](../../configs/improve-performance/gui.toml)과 [연구 후보 설정](../../configs/improve-performance/gui-candidate.toml)은 각자의 번들과 보정 파일을 짝지어 사용한다. 점예측과 SHAP·Grad-CAM·IG에는 선택한 번들의 같은 모델을 사용한다.

### 전체 네트워크를 다시 학습하려면

인코더까지 미세조정하는 경우에는 기존과 동일한 seed의 FT·CNN으로 시작한다. 아래 명령은 seed 42 조건이며, 세 seed 전체는 `--seeds 42 2026 3407`로 실행한다.

```powershell
uv run python scripts/fma_loss_comparison.py --mode end-to-end --device cuda --seeds 42
```

기존 전체 학습과 마찬가지로 epoch별 체크포인트를 사용한다. 고정 인코더의 손실 비교와 전체 미세조정은 서로 다른 실험이다.

## 유사곡 절사평균 기준 잔차 회귀

공식 FMA Medium 전처리 데이터와 앞서 학습한 세 seed의 CNN·FT run을 사용한다. 기존 횟수 MAE 모델까지 비교하려면 위의 고정 인코더 손실 비교 산출물도 필요하다. 저장소 루트에서 실행한다. [실험 설계 및 MAPE 정의](similar-track-plan.md)

```powershell
uv run python scripts/fma_similar_neighbors.py
uv run python scripts/fma_similar_training.py --device cuda
uv run python scripts/fma_similar_evaluation.py
```

첫 명령이 학습 카탈로그에서 곡별 유사곡 통계를 만든다. 두 번째 명령이 인코더 표현을 추출하고 각 곡의 실제 재생 수를 분모로 하는 MAPE로 예측기를 학습한다. 세 번째 명령이 검증·테스트 지표를 모은다. 로컬 가중치와 평가 결과는 `runs/fma-similar-tracks/`에 있다.

### 음원 한 곡 예측

학습한 seed 42의 가중치와 학습 카탈로그로 다음과 같이 예측한다. 입력 음원에 실제 재생 수를 제공할 필요가 없다.

```powershell
uv run python scripts/fma_similar_predict.py data/raw/fma/fma_medium/000/000181.mp3 --genre Rock --segment-start 0
```

JSON의 `predicted_count`는 해당 음원의 예상 재생 수, `trimmed_mean`은 기준이 된 유사곡들의 절사평균, `neighbor_ids`는 선택한 FMA 트랙 ID다. 임의 음원은 경로를 바꿔 넣는다. 장르 생략 시 전체 학습 장르에서 유사곡을 찾으며, 보고된 성능은 장르를 제공한 경우에 해당한다. 동일 카탈로그 파일은 곡과 아티스트를 자동 식별한다. 새 파일에서도 아티스트의 FMA ID를 알면 `--artist-id`로 지정해 해당 아티스트를 제외할 수 있다. 단일 음원 추론은 CPU가 기본이며 카탈로그와 모델을 저장한 로컬 환경에서 실행한다.
