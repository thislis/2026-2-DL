# FMA 정제 데이터셋 v2 생성과 사용

기존 실험의 음향 특성과 연속 Mel 캐시를 사용해 `data/processed/fma-normalized-v2/`를 만든다. 이미 생성한 데이터셋은 아래 **표 형식 입력** 또는 **PyTorch 입력과 증강**부터 시작한다. [정제 계획](plan.md) · [처리 결과와 검증 오차](results.md)

## 데이터셋 생성

저장소 루트에서 PowerShell로 실행한다. 새 환경이 필요하면 `uv sync --locked --python 3.11 --extra fma`로 의존성을 설치한다. 다음 [생성 명령](../../scripts/prepare_fma_normalized_v2.py)은 세 경로의 기본값을 모두 표시한 예다.

```powershell
.\.venv\Scripts\python -B scripts/prepare_fma_normalized_v2.py --source data/processed/fma-medium-large-resplit-v2 --packed-dir runs/fma-stanine-resplit-v2/mel-cache --output data/processed/fma-normalized-v2
```

`--output`에는 새 경로를 지정한다. 생성 후 [데이터 탐색기](../data-explorer/run-guide.md)의 **데이터셋**에서 `fma-normalized-v2`를 선택하면 곡별 수치와 분포를 볼 수 있다.

| 파일 | 내용 |
|---|---|
| `manifest.parquet` | 곡별 메타데이터, 분할, 목표값, 정규화한 음향 특성 148개, 학습 가중치, 원본 Mel 행 번호 |
| `dataset.json`, `feature-stats.csv` | 입력 열 순서와 열별 정규화 통계 |
| `exclusions.csv`, `balance.csv` | 학습에서 제외한 곡과 사유, 가중치 적용 전후 분포 |
| `mel-stats.npz`, `genre_vocab.json` | 학습곡의 Mel 대역별 통계와 장르 사전 |

## 표 형식 입력

`split`으로 학습·검증·테스트를 구분한다. 모델 입력은 아래 음향 열과 장르로 한정한다. 회귀 목표는 `log_listens`, 인기 등급 목표는 `stanine_grade`다. 장르를 인코딩할 때는 학습곡에서 정한 사전을 사용한다.

```python
import json
from pathlib import Path

import pandas as pd

path = Path("data/processed/fma-normalized-v2")
spec = json.loads((path / "dataset.json").read_text(encoding="utf-8"))
features = spec["model_inputs"]["numeric"] + ["genre"]
rows = pd.read_parquet(path / "manifest.parquet")
train = rows.loc[rows["split"] == "training"]
valid = rows.loc[rows["split"] == "validation"]
x_train, y_train = train[features], train["log_listens"]
x_valid, y_valid = valid[features], valid["log_listens"]
```

장르 쏠림을 완화하려면 학습 시 `train["train_weight"]`를 손실 가중치 또는 복원 추출 가중치 중 한 곳에만 적용한다. 검증과 테스트에서는 각 곡을 한 번씩 평가한다. 새 음원의 T148을 변환할 때는 `feature-stats.csv`의 열 순서대로 비유한 값을 `median`으로 채우고, `lower`와 `upper` 사이로 제한한 뒤 `(값 − median) / scale`을 적용한다. 제공된 표에는 이 변환이 이미 적용되어 있다.

## PyTorch 입력과 증강

[PyTorch 로더](../../src/music_popularity/fma/normalized_dataset.py)는 곡별 `mel_row`로 원본 연속 Mel 캐시의 행을 찾는다. 기본 위치는 `runs/fma-stanine-resplit-v2/mel-cache`다. 정제본의 행 번호와 원본 캐시의 행 번호는 제외된 곡 때문에 달라질 수 있다.

```python
from pathlib import Path
from music_popularity.fma.normalized_dataset import NormalizedFMA

path = Path("data/processed/fma-normalized-v2")
dataset = NormalizedFMA(path, "training", augment=True)
sample = dataset[0]
print(sample["track_id"], sample["mel"].shape, sample["x_num"].shape)
valid = NormalizedFMA(path, "validation")
```

한 곡의 입력은 `mel`, `x_num`, `genre_id`, `valid_frame_mask`이며, 같은 딕셔너리에 `track_id`, `log_listens`, `stanine_grade`도 들어 있다. 학습에서 `augment=True`를 쓰면 정규화한 Mel의 시간 구간 하나를 최대 32프레임까지, 주파수 구간 하나를 최대 4대역까지 0으로 가린다. 기본값은 `False`다. 피치·속도를 바꾼 곡이나 서로 다른 음향 특성을 보간한 곡은 실제 재생 수를 알 수 없으므로, 원곡에서 관측한 일부 정보만 가려 학습 예시를 다양화한다.

장르 가중치에 따라 학습곡을 복원 추출하려면 위 예제에 다음 코드를 이어서 실행한다. 같은 곡을 다시 읽을 때도 마스킹 위치는 새로 뽑는다.

```python
from torch.utils.data import DataLoader, WeightedRandomSampler

sampler = WeightedRandomSampler(dataset.train_weights, len(dataset), replacement=True)
loader = DataLoader(dataset, batch_size=16, sampler=sampler)
```

## 검증 오차 비교

필요하면 [비교 스크립트](../../scripts/check_fma_normalized.py)로 원본, 정제본, 가중 정제본의 소형 LightGBM 회귀 오차를 같은 검증곡에서 확인한다. 이 비교는 표 형식 입력만 사용한다.

```powershell
.\.venv\Scripts\python -B scripts/check_fma_normalized.py --dataset data/processed/fma-normalized-v2
```
