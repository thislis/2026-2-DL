# FMA 음원 편집과 비교 청취 실행 가이드

2026-12-12 · [설계와 선택 근거](implementation-plan.md) · [분리 모델 준비](model-setup.md) · [블라인드 청취](listening-guide.md) · [재편곡과 선호 탐색](research-guide.md)

**가장 빠른 시연**은 곡 한 개에서 시작한다. **이 곡, 어떻게 손볼까? → 직접 찾아보기**에서 차이가 표시된 구간을 선택하고 **편집본 만들고 비교하기**를 누른다. 재생 중 원곡과 A·B를 오가며 차이를 듣는다. 예측을 보기 전에 선택을 기록할 수 있다. 자동 관찰이 없는 곡에서도 구간과 대역을 직접 고를 수 있다.

## 1. 기본 GUI 시작

저장소 루트의 PowerShell에서 실행한다. 시스템에 설치한 `uv` 대신 이 작업 공간의 `.\.tools\Scripts\uv.exe`를 써도 된다. [기본 환경과 모델 준비](../next-version/fma-run-guide.md)

```powershell
uv sync --locked --python 3.11 --extra fma --extra gui
.\.venv\Scripts\python.exe -m streamlit run apps/fma_gui.py --server.address 127.0.0.1 --server.port 8502 -- --config configs/fma/gui.toml
```

로컬 브라우저에서 `http://127.0.0.1:8502`를 연다. 이미 실행 중이면 해당 주소를 그대로 사용한다. 모델은 [fusion-s42](../../models/fma/fusion-s42/)를 기본으로 쓴다. FMA 데이터가 없을 때도 **내 음원 업로드**를 쓸 수 있다. 등급과 재생 수 모드를 전환하려면 별도 터미널에서 아래 앱을 실행한다.

```powershell
.\.venv\Scripts\python.exe -m streamlit run apps/fma_stanine_gui.py --server.address 127.0.0.1 --server.port 8503
```

등급 비교는 [오디오 모델 A](../../models/fma/stanine-s42-audio/)에서 지원한다. 유사곡을 쓰는 등급 모델은 원곡·아티스트 제외 조건을 일치시키는 검증이 남아 있어 편집 패널을 표시하지 않는다.

## 2. 곡에서 확인한 차이로 편집하기

MP3·WAV·FLAC 모노 또는 스테레오 파일을 선택한다. 기본 업로드 한도는 파일당 100 MiB, 길이 29초~10분이다. 긴 곡은 중앙 30초나 지정한 시작점부터 최대 30초를 쓴다. FMA 평가곡은 처음부터 읽는다. 모델이 짧은 입력에 덧붙이는 무음은 재생·편집·저장 구간에서 제외한다. **저장하는 파일은 이번에 분석한 클립이다.**

| 편집 목표 | 선택할 내용 | 확인할 소리 |
|---|---|---|
| 직접 찾아보기 | 자동으로 찾은 최대 두 구간 중 하나, 전체 구간 또는 직접 지정 | 비슷한 부분에서 달라진 대역의 비중과 청취 위치 |
| 밝기 조절 · 저중역 조절 | 고역 4–8 kHz 하이 셸프 또는 저중역 200–400 Hz 벨 EQ | 자음과 심벌의 거친 소리, 베이스와 코드의 구별 |
| 보컬 또렷하게 | 보컬과 반주 준비 후 반주 레벨 또는 겹치는 1–4 kHz 일부 감쇠 | 가사 전달력과 반주 존재감 |
| 악기 밸런스 | 드럼 등 한 파트를 정하고 레벨 변경 | 선택한 악기와 나머지의 상대 레벨, 다른 악기 누출 |
| 참조곡 느낌 | 참조 파일의 2~30초를 지정해 전체 믹스 또는 같은 악기를 비교 | 대역 차이가 줄었는지, 원곡의 음색과 정체성이 남는지 |

- **관찰과 설정**은 [파형 분석](../../src/music_popularity/fma/editing/propose.py)에서 나온다. 2초 창을 1초씩 옮기고, 독립적인 비교 창 3개 이상과 비교해 2 dB 이상 같은 방향으로 3창 연속 차이가 날 때 자동 구간을 만든다. 설명 정보가 있으면 후보의 순서를 조정할 수 있다. 모델 기여도의 부호로 편집 방향을 정하지 않는다.
- **편집 세부 설정**에서 구간 이름과 방향, 강도를 바꾼다. 양방향 기본값은 ±1.5 dB다. EQ에서 한 방향을 고르고 비교 기준이 있으면 대역 차이에 맞춰 0.5~3 dB로 설정할 수 있다. 자동 설정을 끄면 직접 조절한다. 클립 안에서 0.4초 이상 선택하고 실제 곡의 시각을 확인한다.
- **직접 내보낸 스템**은 보컬+반주, 드럼+나머지 또는 보컬·드럼·베이스·나머지 네 파트를 받는다. 같은 시작점과 샘플레이트, 채널, 구간 길이를 사용한다. 전체 합이 마스터와 다르면 정렬을 확인하고 스템 합을 비교 원본으로 삼는다. 실제 보컬 파일이 있고 다른 파트를 조절할 때 보컬 고정을 제공한다. 재생용 음량 보정은 전체에 같은 비율로 적용한다.
- **모델로 파트 분리**를 원하면 [HTDemucs·SCNet 설치](model-setup.md)를 따른다. 직접 내보낸 파일과 달리 다른 소리가 섞일 수 있다. 조절할 파트와 나머지를 따로 듣고, 선택 후에는 변경분만 확인한다. 정렬 실패·활동 부족·높은 상관 등으로 보류되면 구간을 바꾸거나 실제 스템을 사용한다.
- **참조곡**은 대역 차이를 줄이는 EQ를 먼저 시험한다. 같은 악기를 맞추려면 양쪽 네 파트를 직접 올리거나 분리한다. 원곡과 참조에 각각 10초 이상을 확보하고 StemFX가 준비되면 효과 추정도 선택할 수 있다. 게인·벨·하이 셸프 중 허용된 효과 하나만 렌더한다. 유효한 변화가 없으면 원곡을 유지한다.

## 3. 듣고 선택하고 저장하기

1. **편집 전 구간 들어보기**에서 원본을 먼저 듣는다. 버전을 만든 뒤 재생 버튼을 누르면 같은 재생 위치에서 원곡과 후보를 바꿀 수 있다. 파형을 클릭해 이동하고, 구간 반복을 해제해 앞뒤의 흐름도 확인한다.
2. [렌더러](../../src/music_popularity/fma/editing/render.py)는 원곡에 한 파트의 변경분만 더하고 양 끝 안쪽 30 ms에서 부드럽게 전환한다. 보정 전에는 선택 범위 밖 샘플을 유지한다. [음량 보정](../../src/music_popularity/fma/editing/measure.py)은 각 버전의 전체 클립에 고정 게인을 적용한다. 허용 차이는 0.2 LU, 트루피크 상한은 −1 dBTP다.
3. **원곡 유지**, **A안**, **B안**, **차이를 모르겠음** 중 하나를 고른다. 통과한 후보가 한 개면 A안만 나온다. **모델 반응 보기**에서는 동일한 모델·장르·유효 길이로 보정된 모든 버전을 재분석한 결과를 본다. 회귀는 로그 재생 수 변화, 등급은 기대 등급 변화와 9개 확률을 보여준다. 실제 인기 변화나 청취 선호를 예측 차이에서 추론할 수 없다.
4. **설정과 음원 저장**에서 `comparison.json`을 받는다. 원곡 또는 후보를 선택했으면 해당 버전의 음량 보정 전 WAV와 비교용 WAV를 받을 수 있다. WAV는 원래 채널·샘플레이트의 32비트 부동소수점이다. 브라우저 비교 플레이어는 16비트 미리듣기이며 48 kHz를 넘으면 재생용으로만 낮춘다. 보정 전 파일은 0 dBFS를 넘을 수 있어 청취용으로는 보정본을 권한다.
5. 분석 보고서를 만들면 [ZIP](../../src/music_popularity/fma/inference/export.py)에 당시의 `edits/comparison.json`이 들어간다. 모델·전처리·입력 식별값, 관찰과 설정, 실제 대역 또는 레벨 변화, 보정량, 예측 차이와 선택이 기록된다. 이전 형식의 조언은 예시로 표시한다. 음원은 ZIP에 포함하지 않는다. 곡이나 모델을 바꾸기 전에 필요한 파일을 저장한다.

### 같은 설정으로 다시 만들기

원곡과 저장된 설정을 넣는다. 새 출력 폴더를 지정한다. 파일명의 `song.mp3` 등은 실제 파일에 맞춘다.

```powershell
.\.venv\Scripts\python.exe scripts/replay_fma_edit.py --source song.mp3 --report comparison.json --output runs/listening/song-01
.\.venv\Scripts\python.exe scripts/replay_fma_edit.py --source mix.wav --report vocal.json --stem vocals=vocal.wav --stem backing=backing.wav --output runs/listening/song-02
```

[재현 도구](../../scripts/replay_fma_edit.py)는 원곡 구간, 기준 파형, 보정 전과 보정 후 PCM의 SHA-256을 확인한 뒤 파일을 쓴다. 직접 올린 스템은 원래 파일을 `--stem 이름=경로`로 모두 지정한다. 이름은 `drums`와 `rest`, `vocals`와 `backing` 또는 `vocals`·`drums`·`bass`·`other`다. 자동 분리는 같은 모델 버전과 장치가 필요하며 미세한 수치 차이로 해시가 달라도 저장을 중단한다. 참조 효과는 실제로 채택한 필터 설정을 재사용하므로 다시 추정하지 않는다.

두 후보가 있는 폴더의 `original.wav`, `A.wav`, `B.wav`, `comparison.json`을 [블라인드 청취 앱](listening-guide.md)이 읽는다. `native-*.wav`는 보정 전 버전이다. 두 후보가 없는 경우는 청취 실험 폴더와 분리한다. 연구용 WAV·MIDI 드럼 교체, 선택 기반 탐색, 장르 라벨 교차 비교와 선택적 Stable Audio 3 연결은 [오프라인 실험](research-guide.md)에 있다.

## 4. 재현 가능한 개발 검증

[평가 절차](evaluation-protocol.md)에 맞춰 FMA Medium v1의 공식 검증 분할에서 아티스트 ID가 없거나 라이선스에 NoDerivatives가 표시된 행을 제외했다. 곡 ID순에서 시드 42로 섞고 아티스트를 중복 없이 뽑아 Electronic·Experimental·Folk·Hip-Hop·Pop·Rock 각 4곡, 총 24곡을 골랐다. 사용 모델은 CPU의 `fusion-s42`이며 입력은 유효 프레임을 표시한 128밴드 log-Mel, T148 음향 통계와 원래 장르다. [FMA 데이터 준비](../next-version/fma-run-guide.md)가 필요하다. `--run`마다 사용하지 않은 이름을 준다.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_fma_edits.py --method manual --run fma-edit-manual-example
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_fma_edits.py --method auto --run fma-edit-auto-example
```

[평가 스크립트](../../scripts/evaluate_fma_edits.py)는 `runs/<run>/tracks.json`에 곡별 관찰·후보·보정·예측·실패 사유를, `summary.json`에 요약을 기록한다. `fixed`는 고정 중심 주파수, `manual`은 전체 구간에서 찾은 주파수, `auto`는 자동 탐색에서 첫 구간, `xai`는 설명을 반영해 정렬한 첫 구간을 쓴다. 자동 방식은 관찰이 없으면 보류한다.

### 2026-12-12 로컬 실측

| 확인한 항목 | 결과 | 해석 범위 |
|---|---|---|
| 수동 구간 · 고역 12곡과 저중역 12곡 | 24/24곡에서 ±1.5 dB 양방향 렌더와 재예측 완료 | `fma-edit-pilot-s42` |
| 자동 탐색 | 19/24곡에서 33구간 관찰, 각 곡의 첫 구간 19/19에서 양방향 완료 | `fma-edit-auto-s42`, 5곡은 자동 제안 보류 |
| 무처리 왕복 | 최대 PCM·로그 예측 오차 모두 0 | 수동 실험 24곡 |
| 음량과 피크 | 최대 차이 0.000001 LU 미만, 최대 −1.0001 dBTP | 수동 실험 후보 48개 |
| 전체 게인만 ±1.5 dB | 절대 로그 변화 중앙값 0.008718에서 보정 후 0.0000196, 보정 후 95백분위 0.000102 | 48개 대조, 같은 모델·전처리·CPU에서만 판독 하한 적용 |
| 보정 후 EQ | 절대 로그 변화 중앙값 0.004565, 48개 중 47개가 대조 하한 초과 | 모델 반응의 크기만 집계 |
| 수동 편집과 재예측 | 첫 곡 1.89초, 나머지 23곡 중앙값 1.86초, 95백분위 2.37초 | 입력 분석·화면 전송·악기 분리 시간 제외 |

Edge에서 실제 곡의 구간 반복·전환, 드럼 분리·레벨 변경, 참조곡 대역 맞춤, WAV·JSON·보고서 저장을 확인했다. 등급 A에서는 FMA 142641로 세 버전의 기대 등급과 9개 확률, 설정 재현을 확인했다. [모델별 동작 확인](model-setup.md)에 분리와 StemFX의 결과가 있다.

### 정답 스템이 있는 경우

[스템 평가](../../scripts/evaluate_fma_stems.py)는 동일한 파트의 정답 편집과 추정 편집을 비교한다. 사용 가능한 MUSDB18-HQ 사본이 있으면 아래 명령을 쓴다. 실험 설정을 조정할 때는 train을 사용하고 고정한 뒤 test를 쓴다. 별도의 곡별 폴더는 `--split local`로 평가할 수 있다.

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_fma_stems.py --root data/raw/musdb18hq --split train --count 8 --target drums --gain-db 1.5 --run stems-train-s42
.\.venv\Scripts\python.exe -X utf8 scripts/evaluate_fma_stems.py --root data/raw/musdb18hq --split test --count 12 --target drums --gain-db 1.5 --run stems-test-s42
```

합성 스테레오 30초 한 건에서 실제 HTDemucs와 SCNet 모두 0 dB 무처리와 구간 밖 보존 검사를 통과했다. CPU 분리 시간은 각각 16.31초, 328.02초였다. 단일 합성 신호의 동작 확인이므로 모델 순위를 정할 근거로 쓰지 않는다. MUSDB18-HQ 실음원, 실제 청취자 선호와 생성 모델 실가중치 품질은 아직 평가하지 않았다.
