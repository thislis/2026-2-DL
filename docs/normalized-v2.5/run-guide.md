# normalized-v2.5 · FMA 1~8등급 데이터셋

기존 [FMA 정제 v2](../fma-normalized/run-guide.md)의 학습·검증·테스트에서 저장된 `stanine_grade`가 9인 곡을 모두 제외했다. v2에 저장된 9등급 하한은 **9,272회**다. 1~8등급의 기준과 곡별 등급, 재생 수, 분할, 순서는 v2를 따른다. 이 버전으로 측정하는 검증·테스트 성능의 대상은 실제 재생 수가 9,271회 이하인 곡이다.

## 분할별 결과

| 분할 | v2 | 9등급 제외 | v2.5 | 남은 곡의 최대 재생 수 |
|---|---:|---:|---:|---:|
| 학습 `training` | 29,491 | 821 | 28,670 | 9,271회 |
| 검증 `validation` | 3,595 | 103 | 3,492 | 9,267회 |
| 테스트 `test` | 2,242 | 95 | 2,147 | 9,266회 |
| **전체** | **35,328** | **1,019** | **34,309** | **9,271회** |

정제 전의 T148 음향 특성을 트랙 ID로 연결했다. 남은 학습곡 28,670개로 열별 정규화 경계·중앙값·스케일, 128개 Mel 대역의 통계, 장르 사전과 출처별 장르 가중치를 다시 계산했다. 검증과 테스트에는 같은 학습 통계를 적용했다. 원본 Mel 캐시는 읽기 전용으로 공유하며, 각 곡은 `mel_row`로 원래 위치를 참조한다.

## 사용 방법

[로컬 데이터 표](../../data/processed/normalized-v2.5/manifest.parquet)는 기존 데이터 탐색기에서 `normalized-v2.5`를 선택하면 열린다. [데이터 명세](../../data/processed/normalized-v2.5/dataset.json)의 `stanine_reference`에는 v2의 고정 등급 경계가, `allowed_grades`에는 이번 버전에서 사용할 1~8등급이 들어 있다. 표 형식 입력, 장르 가중치, 학습용 Mel 마스킹은 v2와 같은 방식으로 사용한다.

```python
from pathlib import Path
from music_popularity.fma.normalized_dataset import NormalizedFMA

path = Path("data/processed/normalized-v2.5")
train = NormalizedFMA(path, "training")
valid = NormalizedFMA(path, "validation")
test = NormalizedFMA(path, "test")
```

## 다시 생성하기

저장소 루트에서 v2의 Python 환경으로 실행한다. [생성 스크립트](../../scripts/prepare_fma_normalized_v25.py)는 기본적으로 `data/processed/fma-normalized-v2`, `data/processed/fma-medium-large-resplit-v2`의 원본 특성, `runs/fma-stanine-resplit-v2/mel-cache`를 읽는다. 기본 출력 경로가 이미 있으면 `--output`으로 새 폴더를 지정한다.

```powershell
.\.venv\Scripts\python -B scripts/prepare_fma_normalized_v25.py
```
