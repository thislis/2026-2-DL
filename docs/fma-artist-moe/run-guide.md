# FMA 아티스트 이력과 구간별 전문가 모델 실행 가이드

[실험 설계](experiment-plan.md) · [파일럿 결과](pilot-results.md) · [모델 구조](model-design.md) · [이력 기준](artist-history.md)

## A·B·C 정식 실험 한 번에 실행

현재 프로젝트 루트(`C:\Users\HeXA\Desktop\2026-2-DL`)에서 PowerShell에 아래 한 줄을 입력한다.

```powershell
.\scripts\run-fma-artist-moe.ps1
```

[일괄 실행기](../../scripts/run-fma-artist-moe.ps1)가 **A → B → C 순서로 총 7개 모델**을 하나씩 학습한다. 시드 42, 최대 50에포크, 에포크당 28,670회 추출과 아래의 조기 종료 규칙을 적용한다. CUDA가 있으면 자동으로 사용한다. 테스트 평가는 별도로 진행한다.

| 순서 | 학습 조건 | 결과 폴더 (`runs/fma-artist-moe/` 기준) |
|---|---|---|
| A · 학습 출처 | D0 혼합, D1 Medium 단독, D2 Large 사전학습 후 Medium 미세조정으로 단일 회귀 3개 | `full-sources-s42/` |
| B · 모델 구조 | D1에서 보조 분류(`aux`)와 전문가 혼합(`moe`) 2개 | `full-heads-s42/` |
| C · 아티스트 이력 | D1에서 이전 작품 수와 관측 마스크를 추가한 단일 회귀와 MoE 2개 | `full-artist-s42/` |

각 결과 폴더의 `metrics.csv`에 완료한 모델의 검증 결과가 모인다. 학습 중에는 해당 모델의 `training.csv`에서 에포크별 진행 상황을 볼 수 있다. 예를 들어 C의 MoE는 `runs/fma-artist-moe/full-artist-s42/D1-moe/`에 저장된다.

실행기는 A를 시작하기 전에 C에서 사용하는 `runs/fma-artist-moe/pilot-history-s42/artist-features.parquet`와 출력 경로를 확인한다. 이력 표가 없는 환경에서는 아래 1절의 이력 생성 명령을 먼저 실행하고 일괄 명령에 `-HistoryPath runs/fma-artist-moe/example-history/artist-features.parquet`를 붙인다. 외부 API 키는 필요 없다.

### 명령 확인과 재실행

- `.\scripts\run-fma-artist-moe.ps1 -DryRun`은 학습 없이 세 명령을 출력한다.
- `.\scripts\run-fma-artist-moe.ps1 -RunName second`는 출력 폴더의 `full`을 `second`로 바꾼다. 선택한 실험의 출력 경로 중 하나라도 이미 존재하면 학습 전에 멈춘다.
- 중간에 실패하면 이후 실험은 실행되지 않는다. 예를 들어 A가 끝나고 B에서 실패했다면 `.\scripts\run-fma-artist-moe.ps1 -StartAt B -RunName retry`로 B와 C를 새로 학습한다. C만 실행할 때는 `-StartAt C`를 쓴다.
- 중단된 **모델 하나**를 마지막 완료 에포크부터 이어가려면 아래 3절의 `--resume-from`을 사용한다. 그 명령은 나머지 모델을 자동으로 시작하지 않는다.

## 준비 사항

저장소 루트의 PowerShell에서 실행한다. [v2.5 데이터셋](../normalized-v2.5/run-guide.md)과 `runs/fma-stanine-resplit-v2/mel-cache/`가 필요하다. FMA 환경이 없는 컴퓨터에서는 먼저 `uv sync --extra fma`로 의존성을 준비한다. 아래 명령의 출력은 모두 예시용 새 경로다. 이미 존재하는 실험 폴더를 다시 쓰려 하면 실행기가 중단한다.

[기본 설정](../../configs/fma-artist-moe/training.toml)은 시드 42 하나를 사용한다. 학습 중 테스트 분할은 열지 않는다. 모든 검증은 가중치 없이 전체 3,492곡에서 수행한다. 각 모델의 체크포인트는 전체 RMSE-log로 고르고, 모델 간 비교는 Medium MAE와 전체 7~8등급 MAE로 판단한다.

| 항목 | CNN·FT / MoE | LightGBM |
|---|---|---|
| 최대 길이 | 50에포크 | 96트리 |
| 검증 간격 | 매 에포크 | 매 트리 |
| 개선 판정 | 기준 RMSE-log보다 0.001 초과 감소 | 동일 |
| 중단 | 7회 연속 개선 미달 | 동일 |
| 선택 | 실제 최저 RMSE-log의 첫 체크포인트 | 실제 최저 RMSE-log의 첫 트리 수 |

예컨대 1.0000에서 0.9995로 낮아지면 가중치는 갱신하고 대기 횟수는 1 늘린다. 이후 0.9988이 되면 기준도 갱신하고 대기 횟수를 0으로 되돌린다. [직전 회귀 실험의 규칙](../level9-get-out/implementation-plan.md)을 따랐다.

## 1. 기준선과 이력 표

[공용 로더](../../src/music_popularity/fma/artist_moe_data.py)는 v2.5 분할·ID·고정 경계와 T148 열 148개를 확인한다. [LightGBM 실행기](../../scripts/fma_artist_moe_trees.py)는 혼합 D0과 Medium 단독 D1에 로그 제곱오차, L1, Poisson, Tweedie, LDS를 각각 적용한다.

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_trees.py --output runs/fma-artist-moe/example-trees
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_history.py --output runs/fma-artist-moe/example-history
```

[이력 실행기](../../scripts/fma_artist_moe_history.py)는 로컬 `data/raw/fma/fma_metadata/`에서 등록일과 발매일을 읽는다. 기본값은 학습 아티스트 100명 예비 표본과 학습·검증 대상곡 전체의 `artist-features.parquet` 생성이다. [집계 코드](../../src/music_popularity/fma/artist_moe_history.py)는 이전 작품 후보에서 같은 제목의 중복과 대상곡의 표기 변형을 보수적으로 제외한다.

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_trees.py --objectives log_mse --history runs/fma-artist-moe/example-history/artist-features.parquet --history-mode none --output runs/fma-artist-moe/example-reference
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_trees.py --objectives log_mse --history runs/fma-artist-moe/example-history/artist-features.parquet --history-mode counts --output runs/fma-artist-moe/example-counts
```

두 명령은 같은 관측·미관측 집단을 비교한다. `none`은 이력을 모델에서 제외하고 `counts`는 이전 작품 수와 관측 여부를 추가한다. 보고서에서 WAPE와 상위 10% 재현율은 0~1 비율이며, 편향은 예측에서 실제를 뺀 값의 평균이다.

## 2. 공개 카탈로그 검색과 외부 청취 기록

[후보 조회 도구](../../scripts/fma_artist_moe_lookup.py)는 아티스트별 대표곡 한 곡을 고른다. 이전 작품이 확인되는 곡을 우선한다. 공개 아티스트명과 곡명만 검색하고 현재 누적 재생 수는 수집하지 않는다. [MusicBrainz 요청 지침](https://musicbrainz.org/doc/MusicBrainz_API/Rate_Limiting)에 맞춰 요청 간격을 두고 연속 오류가 나면 멈춘다.

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_lookup.py --pilot runs/fma-artist-moe/example-history --provider musicbrainz --output runs/fma-artist-moe/example-lookup
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_lookup.py --pilot runs/fma-artist-moe/example-history --provider musicbrainz --previous runs/fma-artist-moe/example-lookup --output runs/fma-artist-moe/example-retry
```

- `--previous`는 동일 출처에서 완료한 곡 조회를 재사용한다. `--limit`은 질의 대상 수를 제한하고 `--all-tracks`는 표본의 모든 대상곡과 이전 곡으로 범위를 넓힌다. Last.fm 메타데이터 검색은 `LASTFM_API_KEY`가 설정된 환경에서 `--provider lastfm`으로 실행한다.
- `candidates.jsonl`에는 반환된 식별자와 이름·곡명·앨범명이, `candidates.csv`에는 후보 상태가 들어간다. 세 항목과 단일 녹음 ID가 일치한 `candidate`도 검토 대상이다. `unmatched`는 해당 대표곡 검색에서 결과가 없었다는 의미다. `ambiguous`, `network_error`, `not_queried`를 구분한다.
- MusicBrainz는 식별자 검색용이다. 과거 청취 통계에는 별도로 확보한 ListenBrainz 또는 Last.fm의 시점별 기록과 관측 범위가 필요하다. 후보 파일을 자동으로 확정하지 않는다.

### 외부 파일이 있을 때

| 파일 | 필수 열 | 규칙 |
|---|---|---|
| 검토한 매칭 CSV | `track_id, artist_id, artist_key, recording_key, status, evidence` | 곡별 한 행. `matched`, `ambiguous`, `unmatched`, `network_error` 중 하나와 검토 근거. 동일인만 확인했다면 녹음 키를 비워 둔다. |
| 청취 이벤트 CSV | `recording_key, listened_at, available_at` | 재생 시간과 최초 관측 가능한 시각을 ISO 8601 UTC로 기록한다. 선택 열 `listener_key`에는 가명 토큰을 쓴다. |
| 관측 기간 CSV | `recording_key, start_at, end_at` | 녹음별로 확인한 완전 관측 구간이다. 시작을 포함하고 끝은 제외한다. |

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_history.py --provider listenbrainz --matches reviewed.csv --events events.csv --coverage coverage.csv --output runs/fma-artist-moe/example-external
```

매칭만 검토했다면 `--events`와 `--coverage`를 함께 생략한다. 식별률과 청취 확보율은 `match-report.csv`에서 따로 집계한다. 청취를 관측할 수 있는 범위가 확인되면 같은 이력 표로 `--history-mode mask`와 `full`을 비교한다. 두 조건 모두 작품 수·앨범 수·활동 기간과 마스크를 쓰며, `full`에서 청취 통계의 실제 값을 추가한다.

## 3. CNN·FT 학습과 이력 인코더

[학습 실행기](../../scripts/fma_artist_moe_train.py)와 [학습 루프](../../src/music_popularity/fma/artist_moe_training.py)는 기존 Mel 캐시와 T148을 사용한다. 정식 설정은 배치 16, 에포크당 28,670회 균일 복원 추출, AdamW 학습률 0.0005, 기울기 노름 상한 1, 장르 드롭아웃 0.05다. 장르 가중치는 손실에만 한 번 적용한다.

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_train.py --output runs/fma-artist-moe/example-sources
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_train.py --schedules D1 --heads aux moe --output runs/fma-artist-moe/example-heads
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_train.py --schedules D1 --heads single moe --history runs/fma-artist-moe/example-history/artist-features.parquet --history-mode counts --output runs/fma-artist-moe/example-artist
```

| 인수 | 동작 |
|---|---|
| `--schedules D0 D1 D2` | 기본은 세 방식 모두다. D2에서 Large 사전학습은 최대 에포크 수의 30%를 반올림해 사용한다. 이후 모든 층을 Medium으로 미세조정한다. 사전학습 중 검증은 기록만 하고 미세조정부터 체크포인트를 선택한다. |
| `--heads single aux moe` | 기본은 단일 회귀다. `aux`는 구간 분류 보조 손실을, `moe`는 세 전문가와 확률 가중합을 적용한다. |
| `--objective log_mse` | 원단위 `l1`, `poisson`, `tweedie`도 지원한다. `--augment`는 학습 중에만 Mel 마스킹을 적용한다. |
| `--epochs 12 --draws-per-epoch 256` | 예비 실행용 축소 설정이다. 검증곡은 전체를 사용한다. |
| `--device cpu` | 기본 CUDA가 없으면 CPU를 쓴다. CUDA에서 지원하는 경우 bfloat16 혼합 정밀도를 쓴다. |

조건별 하위 폴더에 `protocol.json`, `training.csv`, `split-summary.csv`, `model.pt`, `last.pt`, `validation-predictions.parquet`, `metrics.csv`가 생성된다. 게이트가 있으면 `gate-metrics.csv`의 실제 구간별 예측 건수에서 혼동행렬을 읽는다. 초기 점검용 실행에는 `last.pt`가 없을 수 있다.

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_train.py --resume-from runs/fma-artist-moe/example-sources/D1-single --output runs/fma-artist-moe/example-continued
```

재개할 때는 원래 설정·데이터·장치를 사용한다. 마지막 완료 에포크의 모델, 옵티마이저, 난수 상태, 최저점과 대기 횟수를 불러와 새 폴더에 이어 쓴다.

## 4. 검증 선택과 편집 설명

```powershell
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_select.py --baseline runs/fma-artist-moe/example-sources/D1-single --candidate runs/fma-artist-moe/example-sources/D2-single --output runs/fma-artist-moe/example-selection
.\.venv\Scripts\python.exe -B scripts/fma_artist_moe_explain.py --run runs/fma-artist-moe/example-artist/D1-moe --track-id 7762
```

[선택 도구](../../scripts/fma_artist_moe_select.py)는 동일 조건의 검증 예측을 대조하고 `selection.md`와 `selection.json`을 남긴다. 최종 비교를 확정한 뒤에만 새 출력 경로로 `--final-test`를 지정한다. 이력 조건은 같은 자료와 규칙으로 이력 생성기에 `--include-test`를 지정하고 그 표를 `--test-history`로 전달한다.

[설명 도구](../../scripts/fma_artist_moe_explain.py)는 검증곡의 장르와 이력을 고정한다. 기본 동작은 무편집 재예측이다. `--edited`는 같은 훈련 통계로 정규화한 `mel`(1×128×T), `x_num`(148), `valid_frame_mask`(T)를 담은 NPZ다. `edit-comparison.json`에는 예측 차이, 입력과 기울기의 곱을 사용한 국소 설명, MoE의 경우 게이트·전문가 변화분을 기록한다. 설명용 계산은 CPU float32를 사용하므로 GPU 혼합 정밀도 예측과 약간 다를 수 있다.
