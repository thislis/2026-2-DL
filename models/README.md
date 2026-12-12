# FMA 실험별 모델 가중치

[실험 목록 CSV](experiments/manifest.csv)에서 모델별 원본 실행 경로, 데이터셋, 시드별 검증 오차, 선택한 시드, 가중치 경로와 SHA-256을 확인할 수 있다. `weight`는 이 문서가 있는 `models/` 기준이고 `source`는 저장소 루트 기준이다.

| 용도 | 가중치 파일 수 | 위치 |
|---|---:|---|
| 기존 GUI | 2 | [재생 수 Fusion](fma/fusion-s42/) · [9등급 Stanine](fma/stanine-s42-audio/). 두 번들 모두 시드 42를 유지했다. |
| 정식 실험 | 54 | [experiments/](experiments/) 아래에서 CSV의 `main` 행을 확인한다. 이력 실험의 대조군과 기본 LightGBM은 같은 파일을 쓴다. |
| 예비 실험과 동작 확인 | 21 | [파일럿 16개와 학습 재개 확인 1개](experiments/pilot/) · [데모 4개](experiments/demo/) |

같은 실험 조건을 여러 시드로 학습한 경우 **검증 오차가 가장 작은 시드 하나**를 골랐다. 동점이면 작은 시드를 택했다. 테스트 점수는 선택에 쓰지 않았다. 시드별 수치는 각 실험 안에서 비교한다.

## FMA Medium v1 공식 분할

학습 18,002곡, 검증 2,189곡, 테스트 2,242곡으로 아티스트가 겹치지 않는다. T148은 30초 음원에서 추출한 음향 통계 148개, Mel은 같은 구간의 로그 멜 스펙트로그램이다. 아래 표에서 괄호 안의 숫자는 선택한 시드다.

| 실험과 폴더 | 모델과 입력 | 검증 지표 |
|---|---|---|
| [기본 회귀](experiments/medium/) | 전체 평균·장르 평균(42), T148과 장르를 쓰는 RF·LightGBM(42)과 FT-Transformer(3407), Mel과 장르를 쓰는 CNN(2026) | RMSE-log |
| [장르 제외와 결합](experiments/medium/) | 장르를 뺀 FT(2026)·CNN(3407), Mel·T148·장르를 쓰는 Fusion과 FT·CNN 예측 가중 평균 Blend(2026) | RMSE-log |
| [공식 FMA 특성](experiments/medium/t518-s42/) | 공식 음향 특성 518개와 장르를 쓰는 LightGBM(42) | RMSE-log |
| [아티스트 이력](experiments/artist-history/) | 기존 LightGBM에 발매 전 작품 수를 추가(42). 이력이 없으면 [기본 모델](experiments/medium/lightgbm-s42/)을 사용한다. | RMSE-log |
| [손실함수 비교](experiments/loss/) | CNN·FT를 고정하고 로그 제곱오차와 재생 수 절대오차로 각각 학습한 출력층(2026) | WAPE, % |
| [유사곡 회귀](experiments/similar-tracks/) | 음원만 쓰는 직접 회귀와 음원·유사곡 통계로 절사평균을 보정하는 회귀(2026), 유사곡 통계만 쓰는 회귀(3407) | MAPE, 비율 |
| [스테나인 9등급](experiments/stanine/) | Mel·T148·장르를 쓰는 A와 유사곡 통계를 추가한 B(2026) | 등급 MAE |

## Medium·Large 재분할과 정제 실험

아래 모델은 모두 시드 42로 학습했다. [재분할 데이터](experiments/inputs/fma-medium-large-resplit-v2/)는 Medium의 테스트 2,242곡을 고정하고 검증 3,595곡을 따로 뒀다. 두 실험 모두 조건별로 Mel·T148·장르를 입력해 재생 수 회귀(`listens.pt`, RMSE-log)와 9등급 예측(`stanine.pt`, 장르별 등급 MAE의 평균)을 학습했다.

| 조건 | [장르 불균형 처리 16개](experiments/genre-imbalance/) | [9등급 제외와 분포 조정 12개](experiments/level9-get-out/) |
|---|---|---|
| 01 / 02 | 기준선 / 이상치 제거 | 기준선에서 Experimental 장르 포함 / 제외 |
| 03 / 04 | 가중 샘플링 / 장르별 상한 | 9등급 학습곡 제거 후 Experimental 포함 / 제외 |
| 05 / 06 | 이상치 제거에 가중 샘플링 / 장르별 상한 추가 | 평균·중앙값 차이 조정 후 Experimental 포함 / 제외 |
| 07 / 08 | 가중 샘플링과 장르별 상한 / 세 처리 모두 | 해당 없음 |

[아티스트 이력·전문가 혼합 실험](experiments/artist-moe/)은 9등급을 모든 분할에서 제외한 `normalized-v2.5`의 검증 3,492곡에서 RMSE-log로 가중치를 골랐다. 공통 입력은 Mel·T148·장르다.

- [full-sources](experiments/artist-moe/full-sources/)에서 단일 회귀를 혼합 학습(D0), Medium 단독(D1), Large 사전학습 후 Medium 미세조정(D2)으로 비교했다.
- [full-heads](experiments/artist-moe/full-heads/)에서 D1에 보조 구간 분류(`aux`) 또는 전문가 혼합(`moe`)을 추가했다.
- [full-artist](experiments/artist-moe/full-artist/)에서 D1 단일 회귀와 전문가 혼합에 이전 작품 수와 관측 여부를 추가했다.

## 가중치를 사용할 때

- GUI는 [기존 번들](fma/)을 읽는다. 실험 파일은 [데이터셋별 입력 설정](experiments/inputs/)과 모델별 설정을 함께 사용한다. 재분할 실험의 정규화 통계는 각 조건 폴더의 `stats.npz`에 있다.
- [Blend](experiments/medium/blend-s2026/)의 `model.pt`에는 같은 시드의 `cnn`과 `ft` 가중치가 들어 있다. 손실 비교의 두 `head.pt`와 유사곡 회귀의 `audio`·`direct` 출력층은 이 두 인코더를 쓴다. 유사곡 통계를 계산하려면 [검색 설정](experiments/inputs/fma-medium-v1/neighbor-protocol.json)과 별도의 FMA Medium 학습곡 목록 및 음향 특성이 필요하다.
- 일반 신경망 가중치와 조건별 `.pt`는 PyTorch의 `state_dict`다. 전문가 실험의 `model.pt`는 `model_args`로 [ArtistMoE](../src/music_popularity/fma/models/artist_moe.py)를 구성하고 `model`을 읽는다. RF·평균·T148 LightGBM은 `joblib.load`로, T518은 LightGBM의 `Booster`로 읽는다.

## 예비 실험과 가중치가 없는 항목

- [Medium 1,000곡 파일럿](experiments/pilot/medium/)은 CPU·CUDA의 FT와 CNN, CUDA Fusion을 비교했다. [전문가 모델 파일럿](experiments/pilot/artist-moe/)에는 학습 출처·구조·이력·조기 종료 실험과 재개 확인용 가중치가 있다. 재개 전후 파일은 동일해 한 번만 보관했다.
- [데모](experiments/demo/)에는 RF·FT·CNN·Fusion이 있다. 데모 Blend는 FT 비중이 100%여서 FT 파일을 공유한다.
- Spotify PoC 가중치는 로컬에 남아 있지 않았다. 정제본 점검과 전문가 실험의 LightGBM 비교는 평가 결과만 남겼다. 유사곡 절사평균, 구간 보정, 설명·음원 편집·장르 변환에는 별도 인기 예측 가중치가 없으며 외부 사전학습 모델은 공유 대상에서 제외했다.
